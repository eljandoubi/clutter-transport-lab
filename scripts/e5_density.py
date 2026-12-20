"""E5: held-out density error of the flow and calibration of its log-density."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import train_flows

from clutter_transport.calibration import reference_thresholds
from clutter_transport.cli import (
    csv_ints,
    csv_strings,
    describe_options,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.clutter import to_real
from clutter_transport.detectors import exceedance_counts, latent_energy
from clutter_transport.flow import REF_VARIANCE, load_net, log_density, to_data
from clutter_transport.references import energy_isf, true_log_density
from clutter_transport.runs import checkpoint_path, make_clutter, stream_seed

LEVELS = (1e-1, 1e-2, 1e-3)


def log_density_in_chunks(net, x: np.ndarray, rk_steps: int, chunk: int = 2500):
    """Exact-trace model log-density of every row of x."""
    parts = [
        log_density(net, torch.from_numpy(x[i : i + chunk]), rk_steps).numpy()
        for i in range(0, len(x), chunk)
    ]
    return np.concatenate(parts)


def run_one(clutter, net, seed: int, args) -> dict:
    """Density error and false-alarm counts of the density and latent statistics."""
    levels = np.asarray(LEVELS)
    x_c = np.concatenate(
        list(clutter.chunks(args.n_test, stream_seed(clutter, "test")))
    )
    x_r = to_real(x_c).astype(np.float32)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(args.n_model, x_r.shape[1], generator=gen) * math.sqrt(REF_VARIANCE)
    x_model = to_data(net, z, args.rk_steps).numpy()
    log_p_model = log_density_in_chunks(net, x_model, args.rk_steps)
    log_p_test = log_density_in_chunks(net, x_r, args.rk_steps)
    log_p_true = true_log_density(clutter, x_c)
    gap = log_p_true - log_p_test
    threshold = np.quantile(-log_p_model, 1.0 - levels)
    latent = latent_energy(net, x_r, args.rk_steps)
    return {
        "levels": list(LEVELS),
        "n_test": args.n_test,
        "n_model": args.n_model,
        "rk_steps": args.rk_steps,
        "kl_estimate": float(gap.mean()),
        "kl_se": float(gap.std(ddof=1) / math.sqrt(len(gap))),
        "test_nll": float(-log_p_test.mean()),
        "true_nll": float(-log_p_true.mean()),
        "density": exceedance_counts(-log_p_test, threshold).tolist(),
        "latent": exceedance_counts(
            latent, reference_thresholds(clutter.d, levels)
        ).tolist(),
        "oracle": exceedance_counts(
            clutter.energy(x_c), energy_isf(clutter, levels)
        ).tolist(),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="10000,100000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--steps", default="4000,32000")
    p.add_argument("--n-test", type=int, default=20_000)
    p.add_argument("--n-model", type=int, default=20_000)
    p.add_argument("--rk-steps", type=int, default=16)
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.seeds, args.steps = 4, "200", "0,1", "20"
        args.n_test, args.n_model, args.rk_steps = 300, 300, 2
        train_flows.main(["--quick", "--runs-dir", args.runs_dir, "--out", args.out])
    setup_threads()
    path = Path(args.out) / "e5_density.json"
    old = json.loads(path.read_text())["records"] if path.exists() else []
    sizes = (args.n_test, args.n_model)
    records = [r for r in old if (r["n_test"], r["n_model"]) == sizes]
    seen = {(r["model"], r["d"], r["n_train"], r["seed"], r["step"]) for r in records}
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        for n in csv_ints(args.n_train):
            for seed in csv_ints(args.seeds):
                for step in csv_ints(args.steps):
                    if (model, args.d, n, seed, step) in seen:
                        continue
                    start = time.time()
                    net = load_net(
                        checkpoint_path(args.runs_dir, clutter, n, seed, step)
                    )
                    records.append(
                        {"model": model, "d": args.d, "n_train": n, "seed": seed}
                        | {"step": step}
                        | run_one(clutter, net, seed, args)
                        | {"seconds": round(time.time() - start, 1)}
                    )
                    print(model, n, seed, step, records[-1]["seconds"], "s", flush=True)
                    meta = {"options": describe_options(args), **machine_state()}
                    write_json(path, {"meta": meta, "records": records})


if __name__ == "__main__":
    main(sys.argv[1:])

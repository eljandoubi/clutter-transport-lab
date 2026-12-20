"""E1: measured against nominal false-alarm rate on a large clutter-only test set."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import train_flows

from clutter_transport.calibration import LEVELS, evaluate_counts, reference_thresholds
from clutter_transport.cli import (
    csv_ints,
    csv_strings,
    describe_options,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.detectors import exceedance_counts, latent_energy
from clutter_transport.flow import load_net
from clutter_transport.references import plugin_expected_pfa
from clutter_transport.runs import (
    checkpoint_path,
    holdout,
    make_clutter,
    training_data,
)

INTEGRATION_STEPS = (2, 4, 8, 16, 32)
REFERENCE_STEPS = 64


def integration_check(net, clutter, n: int) -> dict:
    """Energy and exceedance differences of K-step RK4 against a 64-step solution."""
    x = holdout(clutter, n, "test")
    thr = reference_thresholds(clutter.d, LEVELS)
    ref = latent_energy(net, x, REFERENCE_STEPS)
    tail = ref > thr[2]
    out = {
        "n": n,
        "reference_counts": exceedance_counts(ref, thr).tolist(),
        "by_steps": {},
    }
    for k in INTEGRATION_STEPS:
        energy = latent_energy(net, x, k)
        rel = np.abs(energy - ref) / ref
        out["by_steps"][str(k)] = {
            "median_rel_error": float(np.median(rel)),
            "max_rel_error": float(rel.max()),
            "tail_max_rel_error": float(rel[tail].max()) if tail.any() else 0.0,
            "counts": exceedance_counts(energy, thr).tolist(),
        }
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2,k05")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="1000,10000,100000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--step", type=int, default=32000)
    p.add_argument("--n-test", type=int, default=2_000_000)
    p.add_argument("--rk-steps", type=int, default=16)
    p.add_argument("--n-integration", type=int, default=100_000)
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.seeds, args.step = 4, "200", "0,1", 20
        args.n_test, args.rk_steps, args.n_integration = 2000, 2, 1000
        train_flows.main(["--quick", "--runs-dir", args.runs_dir, "--out", args.out])
    setup_threads()
    path = Path(args.out) / "e1_calibration.json"
    done = json.loads(path.read_text()) if path.exists() else {"records": []}
    records = [r for r in done["records"] if r["n_test"] == args.n_test]
    seen = {(r["model"], r["d"], r["n_train"], r["seed"], r["step"]) for r in records}
    integration_path = Path(args.out) / "e1_integration.json"
    old = []
    if integration_path.exists():
        old = json.loads(integration_path.read_text())["rows"]
    integration = {(r["model"], r.get("d", args.d), r["n_train"]): r for r in old}
    thresholds = reference_thresholds(args.d, LEVELS)
    expected = {
        str(n): plugin_expected_pfa(n, args.d, thresholds).tolist()
        for n in csv_ints(args.n_train)
    }
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        for n in csv_ints(args.n_train):
            for seed in csv_ints(args.seeds):
                if (model, args.d, n, seed, args.step) in seen:
                    continue
                start = time.time()
                net = load_net(
                    checkpoint_path(args.runs_dir, clutter, n, seed, args.step)
                )
                train = training_data(clutter, n, seed)
                counts = evaluate_counts(
                    clutter, train, {args.step: net}, args.n_test, args.rk_steps
                )
                records.append(
                    {"model": model, "d": args.d, "n_train": n, "seed": seed}
                    | {
                        "step": args.step,
                        **counts,
                        "seconds": round(time.time() - start, 1),
                    }
                )
                if seed == 0:
                    check = integration_check(net, clutter, args.n_integration)
                    row = {"model": model, "d": args.d, "n_train": n} | check
                    integration[(model, args.d, n)] = row
                print(model, n, seed, records[-1]["seconds"], "s", flush=True)
                meta = {
                    "options": describe_options(args),
                    "levels": list(LEVELS),
                    "plugin_expected_gauss": expected,
                    **machine_state(),
                }
                write_json(path, {"meta": meta, "records": records})
    if integration:
        write_json(
            integration_path,
            {"options": describe_options(args), "rows": list(integration.values())},
        )


if __name__ == "__main__":
    main(sys.argv[1:])

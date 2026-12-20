"""E2: false-alarm calibration and held-out flow-matching loss against steps."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import train_flows

from clutter_transport.calibration import LEVELS, evaluate_counts
from clutter_transport.cli import (
    csv_ints,
    csv_strings,
    describe_options,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.flow import (
    gaussian_optimal_field,
    gaussian_optimal_loss,
    heldout_fm_loss,
    load_net,
)
from clutter_transport.runs import (
    checkpoint_path,
    holdout,
    make_clutter,
    training_data,
)


def real_covariance(clutter) -> np.ndarray:
    """Covariance of [Re x, Im x] for Gaussian clutter."""
    return np.kron(np.eye(2), clutter.covariance / 2.0)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2,k05")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="1000,10000,100000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--steps", default="250,500,1000,2000,4000,8000,16000,32000")
    p.add_argument("--n-test", type=int, default=200_000)
    p.add_argument("--n-loss", type=int, default=50_000)
    p.add_argument("--rk-steps", type=int, default=8)
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.seeds, args.steps = 4, "200", "0,1", "10,20"
        args.n_test, args.n_loss, args.rk_steps = 2000, 1000, 2
        train_flows.main(["--quick", "--runs-dir", args.runs_dir, "--out", args.out])
    setup_threads()
    steps = csv_ints(args.steps)
    path = Path(args.out) / "e2_budget.json"
    old = json.loads(path.read_text())["records"] if path.exists() else []
    records = [r for r in old if r["n_test"] == args.n_test]
    seen = {(r["model"], r["d"], r["n_train"], r["seed"]) for r in records}
    gauss = make_clutter("gauss", args.d)
    gauss_x = torch.from_numpy(holdout(gauss, args.n_loss, "validation"))
    field = gaussian_optimal_field(real_covariance(gauss))
    optimum = {"gauss": heldout_fm_loss(field, gauss_x)}
    exact = {"gauss": gaussian_optimal_loss(real_covariance(gauss))}
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        loss_x = torch.from_numpy(holdout(clutter, args.n_loss, "validation"))
        for n in csv_ints(args.n_train):
            for seed in csv_ints(args.seeds):
                if (model, args.d, n, seed) in seen:
                    continue
                start = time.time()
                nets = {
                    s: load_net(checkpoint_path(args.runs_dir, clutter, n, seed, s))
                    for s in steps
                }
                counts = evaluate_counts(
                    clutter,
                    training_data(clutter, n, seed),
                    nets,
                    args.n_test,
                    args.rk_steps,
                )
                counts["fm_loss"] = {
                    str(s): heldout_fm_loss(net, loss_x) for s, net in nets.items()
                }
                records.append(
                    {"model": model, "d": args.d, "n_train": n, "seed": seed} | counts
                )
                print(model, n, seed, round(time.time() - start, 1), "s", flush=True)
                meta = {"options": describe_options(args), "levels": list(LEVELS)}
                meta |= {"optimal_loss": optimum, "optimal_loss_exact": exact}
                meta |= machine_state()
                write_json(path, {"meta": meta, "records": records})


if __name__ == "__main__":
    main(sys.argv[1:])

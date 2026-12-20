"""E5 solver check: the flow log-density and its divergence against RK4 steps."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import train_flows
from e5_density import log_density_in_chunks

from clutter_transport.cli import (
    csv_ints,
    csv_strings,
    describe_options,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.clutter import to_real
from clutter_transport.flow import load_net
from clutter_transport.references import true_log_density
from clutter_transport.runs import checkpoint_path, make_clutter, stream_seed


def check_one(clutter, net, steps: list[int], n_points: int) -> dict:
    """Divergence and log-density gap to the finest solver for each step count."""
    x_c = np.concatenate(list(clutter.chunks(n_points, stream_seed(clutter, "test"))))
    x_r = to_real(x_c).astype(np.float32)
    true = true_log_density(clutter, x_c)
    density = {k: log_density_in_chunks(net, x_r, k) for k in steps}
    finest = density[max(steps)]
    out = {}
    for k, log_p in density.items():
        gap = true - log_p
        out[str(k)] = {
            "kl": float(gap.mean()),
            "kl_se": float(gap.std(ddof=1) / math.sqrt(len(gap))),
            "kl_minus_finest": float(gap.mean() - (true - finest).mean()),
            "mean_abs_diff": float(np.mean(np.abs(log_p - finest))),
            "max_abs_diff": float(np.max(np.abs(log_p - finest))),
        }
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="100000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--step", type=int, default=32000)
    p.add_argument("--n-points", type=int, default=5000)
    p.add_argument(
        "--rk-steps", default="4,8,16,32", help="the largest is the reference"
    )
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.seeds, args.step = 4, "200", "0,1", 20
        args.n_points, args.rk_steps, args.models = 300, "2,4", "gauss,k2"
        train_flows.main(["--quick", "--runs-dir", args.runs_dir, "--out", args.out])
    setup_threads()
    steps = csv_ints(args.rk_steps)
    records = []
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        for n in csv_ints(args.n_train):
            for seed in csv_ints(args.seeds):
                start = time.time()
                path = checkpoint_path(args.runs_dir, clutter, n, seed, args.step)
                result = check_one(clutter, load_net(path), steps, args.n_points)
                records.append(
                    {"model": model, "d": args.d, "n_train": n, "seed": seed}
                    | {"step": args.step, "n_points": args.n_points}
                    | {"by_steps": result}
                    | {"seconds": round(time.time() - start, 1)}
                )
                print(model, n, seed, records[-1]["seconds"], "s", flush=True)
    meta = {"options": describe_options(args), **machine_state()}
    write_json(Path(args.out) / "e5_rk_check.json", {"meta": meta, "records": records})


if __name__ == "__main__":
    main(sys.argv[1:])

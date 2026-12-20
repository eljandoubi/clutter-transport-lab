"""Pick the learning rate and width on a validation stream that no experiment uses."""

from __future__ import annotations

import argparse
import math
import sys
import time

import torch

from clutter_transport.calibration import evaluate_counts
from clutter_transport.cli import (
    csv_floats,
    csv_ints,
    csv_strings,
    describe_options,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.flow import heldout_fm_loss, load_net
from clutter_transport.runs import (
    checkpoint_path,
    holdout,
    make_clutter,
    train_run,
    training_data,
)

LEVELS = (1e-1, 1e-2, 1e-3)
PILOT_SEED = 100  # the experiments use seeds 0 to 4


def validate(clutter, n, lr, hidden, steps, args, val_x) -> list[dict]:
    """Train one setting and score every checkpoint on the validation stream."""
    tag = f"_lr{lr:g}_h{hidden}"
    train_run(
        clutter, n, PILOT_SEED, steps, args.runs_dir, tag=tag, lr=lr, hidden=hidden
    )
    nets = {
        s: load_net(checkpoint_path(args.runs_dir, clutter, n, PILOT_SEED, s, tag))
        for s in steps
    }
    out = evaluate_counts(
        clutter,
        training_data(clutter, n, PILOT_SEED),
        nets,
        args.n_val,
        args.rk_steps,
        LEVELS,
        stream="validation",
    )
    rows = []
    for s in steps:
        counts = out["learned"][str(s)]
        ratios = [c / args.n_val / a for c, a in zip(counts, LEVELS, strict=True)]
        errors = [abs(math.log10(max(r, 1e-3))) for r in ratios]
        rows.append(
            {
                "model": clutter.name,
                "n_train": n,
                "lr": lr,
                "hidden": hidden,
                "step": s,
                "ratio_by_level": ratios,
                "mean_abs_log10_ratio": sum(errors) / len(errors),
                "val_fm_loss": heldout_fm_loss(nets[s], val_x),
            }
        )
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs_pilot")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="10000,100000")
    p.add_argument("--lrs", default="0.0005,0.001,0.002")
    p.add_argument("--hiddens", default="128,256")
    p.add_argument("--steps", default="2000,8000")
    p.add_argument("--n-val", type=int, default=200_000)
    p.add_argument("--rk-steps", type=int, default=8)
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.lrs, args.hiddens = 4, "200", "0.001", "16"
        args.steps, args.n_val, args.models = "10,20", 2000, "gauss"
    setup_threads()
    rows = []
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        val_x = torch.from_numpy(
            holdout(clutter, min(args.n_val, 50_000), "validation")
        )
        for n in csv_ints(args.n_train):
            for lr in csv_floats(args.lrs):
                for hidden in csv_ints(args.hiddens):
                    start = time.time()
                    rows += validate(
                        clutter, n, lr, hidden, csv_ints(args.steps), args, val_x
                    )
                    print(model, n, lr, hidden, round(time.time() - start, 1), "s")
    meta = {"options": describe_options(args), "levels": LEVELS, "seed": PILOT_SEED}
    write_json(
        f"{args.out}/pilot_validation.json",
        {"meta": {**meta, **machine_state()}, "rows": rows},
    )


if __name__ == "__main__":
    main(sys.argv[1:])

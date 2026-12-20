"""Train every flow of the study once and save the EMA weights at a set of steps."""

from __future__ import annotations

import argparse
import sys

from clutter_transport.cli import (
    csv_ints,
    csv_strings,
    describe_options,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.runs import make_clutter, train_run

QUICK = {"d": 4, "n_train": "200", "seeds": "0,1", "steps": "10,20", "hidden": 16}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs", help="weights go here (not in git)")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2,k05")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="1000,10000,100000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--steps", default="250,500,1000,2000,4000,8000,16000,32000")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--coupling", default="independent")
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        for key, value in QUICK.items():
            setattr(args, key, value)
    setup_threads()
    summary = []
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        for n in csv_ints(args.n_train):
            for seed in csv_ints(args.seeds):
                info = train_run(
                    clutter,
                    n,
                    seed,
                    csv_ints(args.steps),
                    args.runs_dir,
                    hidden=args.hidden,
                    batch=args.batch,
                    lr=args.lr,
                    coupling=args.coupling,
                )
                loss = info["loss_every_100_steps"]
                summary.append(
                    {
                        "model": model,
                        "d": args.d,
                        "n_train": n,
                        "seed": seed,
                        "seconds": info["seconds"],
                        "last_train_loss": loss[-1] if loss else None,
                    }
                )
                print(model, n, seed, info["seconds"], "s", flush=True)
    meta = {"options": describe_options(args), **machine_state()}
    write_json(f"{args.out}/train_summary.json", {"meta": meta, "runs": summary})


if __name__ == "__main__":
    main(sys.argv[1:])

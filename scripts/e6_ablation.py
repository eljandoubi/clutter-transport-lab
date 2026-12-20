"""E6: minibatch optimal-transport coupling and network width against the baseline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
from clutter_transport.flow import heldout_fm_loss, load_net
from clutter_transport.runs import (
    checkpoint_path,
    holdout,
    make_clutter,
    train_run,
    training_data,
)

LR = 0.002
VARIANTS = {
    "main": {"tag": "", "hidden": 128, "batch": 512, "coupling": "independent"},
    "independent_b256": {
        "tag": "_ind256",
        "hidden": 128,
        "batch": 256,
        "coupling": "independent",
    },
    "ot_b256": {"tag": "_ot256", "hidden": 128, "batch": 256, "coupling": "ot"},
    "width_256": {
        "tag": "_w256",
        "hidden": 256,
        "batch": 512,
        "coupling": "independent",
    },
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--step", type=int, default=8000)
    p.add_argument("--n-test", type=int, default=200_000)
    p.add_argument("--n-loss", type=int, default=50_000)
    p.add_argument("--rk-steps", type=int, default=8)
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.seeds, args.step = 4, 200, "0", 20
        args.n_test, args.n_loss, args.rk_steps, args.models = 2000, 1000, 2, "gauss"
        train_flows.main(["--quick", "--runs-dir", args.runs_dir, "--out", args.out])
    setup_threads()
    path = Path(args.out) / "e6_ablation.json"
    old = json.loads(path.read_text())["records"] if path.exists() else []
    records = [r for r in old if r["n_test"] == args.n_test]
    seen = {(r["variant"], r["model"], r["d"], r["seed"]) for r in records}
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        loss_x = torch.from_numpy(holdout(clutter, args.n_loss, "test"))
        for name, spec in VARIANTS.items():
            for seed in csv_ints(args.seeds):
                if (name, model, args.d, seed) in seen:
                    continue
                start = time.time()
                if name != "main":
                    options = {k: v for k, v in spec.items() if k != "tag"}
                    if args.quick:
                        options["hidden"] //= 8
                    train_run(
                        clutter,
                        args.n_train,
                        seed,
                        [args.step],
                        args.runs_dir,
                        tag=spec["tag"],
                        lr=LR,
                        **options,
                    )
                net = load_net(
                    checkpoint_path(
                        args.runs_dir,
                        clutter,
                        args.n_train,
                        seed,
                        args.step,
                        spec["tag"],
                    )
                )
                counts = evaluate_counts(
                    clutter,
                    training_data(clutter, args.n_train, seed),
                    {args.step: net},
                    args.n_test,
                    args.rk_steps,
                )
                counts["fm_loss"] = heldout_fm_loss(net, loss_x)
                records.append(
                    {"variant": name, "model": model, "d": args.d, "seed": seed}
                    | {"n_train": args.n_train, "step": args.step}
                    | counts
                    | {"seconds": round(time.time() - start, 1)}
                )
                print(name, model, seed, records[-1]["seconds"], "s", flush=True)
                meta = {"options": describe_options(args), "levels": list(LEVELS)}
                meta |= {"variants": VARIANTS, "lr": LR, **machine_state()}
                write_json(path, {"meta": meta, "records": records})


if __name__ == "__main__":
    main(sys.argv[1:])

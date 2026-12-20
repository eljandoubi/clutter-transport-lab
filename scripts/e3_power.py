"""E3: probability of detection at a fixed measured false-alarm rate, SNR sweep."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import train_flows

from clutter_transport.cli import (
    csv_ints,
    csv_strings,
    describe_options,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.clutter import (
    inject_target,
    mahalanobis_energy,
    steering_vector,
    to_real,
)
from clutter_transport.detectors import (
    covariance_estimate,
    latent_energy,
    matched_filter_statistics,
    partial_auc,
)
from clutter_transport.flow import load_net
from clutter_transport.references import (
    energy_isf,
    energy_pd_gaussian,
    matched_filter_isf,
    matched_filter_pd_gaussian,
)
from clutter_transport.runs import (
    checkpoint_path,
    make_clutter,
    stream_seed,
    training_data,
)

DETECTORS = (
    "oracle_mf",
    "oracle_nmf",
    "oracle_energy",
    "plugin_mf",
    "plugin_nmf",
    "plugin_energy",
    "learned_energy",
)
TARGET_DOPPLER = 1.0
SNR_DB = (0, 4, 8, 12, 16, 20, 24)
ALPHAS = (1e-2, 1e-3)
PAUC_MAX_PFA = 1e-2


def statistics(x, clutter, cov_hat, steering, net, rk_steps) -> dict:
    """Every detector statistic on the rows of x."""
    mf_o, nmf_o = matched_filter_statistics(x, clutter.covariance, steering)
    mf_p, nmf_p = matched_filter_statistics(x, cov_hat, steering)
    return {
        "oracle_mf": mf_o,
        "oracle_nmf": nmf_o,
        "oracle_energy": clutter.energy(x),
        "plugin_mf": mf_p,
        "plugin_nmf": nmf_p,
        "plugin_energy": mahalanobis_energy(x, cov_hat),
        "learned_energy": latent_energy(net, to_real(x).astype(np.float32), rk_steps),
    }


def stream(clutter, n: int, kind: str) -> np.ndarray:
    return np.concatenate(list(clutter.chunks(n, stream_seed(clutter, kind))))


def run_one(clutter, train, net, args) -> dict:
    """Pd at fixed measured Pfa and partial ROC area for every detector and SNR."""
    p = steering_vector(clutter.d, TARGET_DOPPLER)
    cov_hat = covariance_estimate(train)
    args_stat = (clutter, cov_hat, p, net, args.rk_steps)
    null = statistics(stream(clutter, args.n_cal, "test"), *args_stat)
    threshold = {
        name: [float(np.quantile(null[name], 1.0 - a)) for a in ALPHAS]
        for name in DETECTORS
    }
    base = stream(clutter, args.n_target, "target")
    rng = np.random.default_rng(stream_seed(clutter, "target"))
    pd = {name: [[] for _ in ALPHAS] for name in DETECTORS}
    pauc = {name: [] for name in DETECTORS}
    for snr_db in SNR_DB:
        alt = statistics(inject_target(clutter, base, p, snr_db, rng), *args_stat)
        for name in DETECTORS:
            for i, thr in enumerate(threshold[name]):
                pd[name][i].append(float(np.mean(alt[name] > thr)))
            pauc[name].append(partial_auc(null[name], alt[name], PAUC_MAX_PFA))
    out = {"snr_db": list(SNR_DB), "alphas": list(ALPHAS), "pd": pd, "pauc": pauc}
    if clutter.nu is None:
        snr = 10.0 ** (np.asarray(SNR_DB) / 10.0)
        thr_e = energy_isf(clutter, np.asarray(ALPHAS))
        thr_m = matched_filter_isf(clutter, np.asarray(ALPHAS))
        out["theory"] = {
            "oracle_energy": [
                energy_pd_gaussian(clutter.d, snr, t).tolist() for t in thr_e
            ],
            "oracle_mf": [matched_filter_pd_gaussian(snr, t).tolist() for t in thr_m],
        }
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2,k05")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="10000,100000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--step", type=int, default=32000)
    p.add_argument("--n-cal", type=int, default=400_000)
    p.add_argument("--n-target", type=int, default=50_000)
    p.add_argument("--rk-steps", type=int, default=8)
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.seeds, args.step = 4, "200", "0,1", 20
        args.n_cal, args.n_target, args.rk_steps = 2000, 500, 2
        train_flows.main(["--quick", "--runs-dir", args.runs_dir, "--out", args.out])
    setup_threads()
    path = Path(args.out) / "e3_power.json"
    old = json.loads(path.read_text())["records"] if path.exists() else []
    records = [
        r for r in old if (r["n_cal"], r["n_target"]) == (args.n_cal, args.n_target)
    ]
    seen = {(r["model"], r["n_train"], r["seed"], r["step"]) for r in records}
    for model in csv_strings(args.models):
        clutter = make_clutter(model, args.d)
        for n in csv_ints(args.n_train):
            for seed in csv_ints(args.seeds):
                if (model, n, seed, args.step) in seen:
                    continue
                start = time.time()
                net = load_net(
                    checkpoint_path(args.runs_dir, clutter, n, seed, args.step)
                )
                result = run_one(clutter, training_data(clutter, n, seed), net, args)
                records.append(
                    {"model": model, "d": args.d, "n_train": n, "seed": seed}
                    | {
                        "step": args.step,
                        "n_cal": args.n_cal,
                        "n_target": args.n_target,
                    }
                    | result
                    | {"seconds": round(time.time() - start, 1)}
                )
                print(model, n, seed, records[-1]["seconds"], "s", flush=True)
                meta = {
                    "options": describe_options(args),
                    "target_doppler": TARGET_DOPPLER,
                }
                meta |= machine_state()
                write_json(path, {"meta": meta, "records": records})


if __name__ == "__main__":
    main(sys.argv[1:])

"""E4: patch anomalies and scene shifts for learned, plug-in and oracle detectors."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import train_flows
from scipy import special

from clutter_transport.calibration import LEVELS, plugin_state
from clutter_transport.cli import (
    csv_ints,
    csv_strings,
    describe_options,
    earlier_records,
    machine_state,
    setup_threads,
    write_json,
)
from clutter_transport.clutter import (
    Clutter,
    inject_target,
    mahalanobis_energy,
    steering_vector,
    to_real,
)
from clutter_transport.detectors import (
    ks_distance,
    latent_energy,
    matched_filter_statistics,
)
from clutter_transport.flow import load_net
from clutter_transport.references import energy_sf
from clutter_transport.runs import (
    TEXTURES,
    checkpoint_path,
    make_clutter,
    stream_seed,
    training_data,
)
from clutter_transport.stats import auroc

N_CELLS = 16
N_CONTAMINATED = 2
SCENE_CELLS = 64
PATCH_SNR_DB = (8, 12, 16)
OUTLIER_POWER = 4.0
SHIFT_RHOS = (0.7, 0.9)
RESUME_OPTIONS = ("n_windows", "n_scenes", "rk_steps")
# Steering Doppler in radians per cell: the target cases use 1.0, the ridge cases 0.
DOPPLER = {"target": 1.0, "ridge": 0.0}


def cell_scores(x, clutter, cov_hat, net, rk_steps) -> dict:
    """Energy statistic of every detector for each row of x."""
    return {
        "oracle_energy": clutter.energy(x),
        "plugin_energy": mahalanobis_energy(x, cov_hat),
        "learned_energy": latent_energy(net, to_real(x).astype(np.float32), rk_steps),
    }


def contaminate(clutter, cells, label, steering, rng) -> np.ndarray:
    """Replace N_CONTAMINATED random cells of every window by a target or an outlier."""
    n = cells.shape[0]
    picks = np.argsort(rng.random((n, N_CELLS)), axis=1)[:, :N_CONTAMINATED]
    rows = np.arange(n)[:, None]
    hit = cells[rows, picks].reshape(-1, clutter.d)
    if label == "power_x4":
        hit = hit * np.sqrt(OUTLIER_POWER)
    else:
        hit = inject_target(clutter, hit, steering, int(label.split("_")[1][:-2]), rng)
    cells = cells.copy()
    cells[rows, picks] = hit.reshape(n, N_CONTAMINATED, clutter.d)
    return cells


def patch_auroc(clutter, cov_hat, net, args, rngs) -> dict:
    """AUROC of the largest cell statistic of a window, clean against contaminated."""
    n, d = args.n_windows, clutter.d
    steering = {kind: steering_vector(d, DOPPLER[kind]) for kind in rngs}

    def window_scores(cells, kind) -> dict:
        flat = cells.reshape(-1, d)
        stats = cell_scores(flat, clutter, cov_hat, net, args.rk_steps)
        mf = matched_filter_statistics(flat, clutter.covariance, steering[kind])
        stats["oracle_mf"] = mf[0]
        return {k: v.reshape(n, N_CELLS).max(axis=1) for k, v in stats.items()}

    clean = clutter.sample(n * N_CELLS, rngs["target"]).reshape(n, N_CELLS, d)
    out = {}
    for kind, rng in rngs.items():
        negative = window_scores(clean, kind)
        labels = [f"{kind}_{s}db" for s in PATCH_SNR_DB]
        for label in labels + (["power_x4"] if kind == "target" else []):
            fresh = clutter.sample(n * N_CELLS, rng).reshape(n, N_CELLS, d)
            cells = contaminate(clutter, fresh, label, steering[kind], rng)
            positive = window_scores(cells, kind)
            keep = [k for k in negative if label != "power_x4" or k != "oracle_mf"]
            out[label] = {k: auroc(negative[k], positive[k]) for k in keep}
    return out


def shifted_models(clutter) -> dict:
    """Clutter models used as shifted scenes: covariance and texture mismatch."""
    models = {f"rho_{r}": Clutter(clutter.d, r, clutter.nu) for r in SHIFT_RHOS}
    for name, nu in TEXTURES.items():
        if nu != clutter.nu:
            models[f"texture_{name}"] = Clutter(clutter.d, clutter.rho, nu)
    return models


def scene_auroc(clutter, cov_hat, nu_hat, net, args, rng) -> tuple[dict, dict]:
    """AUROC of the scene KS distance for each shift, and the nominal median."""
    d = clutter.d

    def gamma_cdf(v):
        return special.gammainc(d, v)

    cdf = {
        "oracle_energy": lambda v: 1.0 - energy_sf(clutter, v),
        "plugin_gauss": gamma_cdf,
        "learned_energy": gamma_cdf,
    }
    statistic = {k: k for k in cdf} | {"plugin_gauss": "plugin_energy"}
    if nu_hat is not None:
        compound = Clutter(d, clutter.rho, nu_hat)
        cdf["plugin_compound"] = lambda v: 1.0 - energy_sf(compound, v)
        statistic["plugin_compound"] = "plugin_energy"

    def ks_scores(model) -> dict:
        x = model.sample(args.n_scenes * SCENE_CELLS, rng)
        stats = cell_scores(x, clutter, cov_hat, net, args.rk_steps)
        return {
            k: ks_distance(
                stats[statistic[k]].reshape(args.n_scenes, SCENE_CELLS), cdf[k]
            )
            for k in cdf
        }

    nominal = ks_scores(clutter)
    out = {}
    for label, model in shifted_models(clutter).items():
        shifted = ks_scores(model)
        out[label] = {k: auroc(nominal[k], shifted[k]) for k in cdf}
    return out, {k: float(np.median(v)) for k, v in nominal.items()}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--models", default="gauss,k2,k05")
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--n-train", default="10000,100000")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--step", type=int, default=32000)
    p.add_argument("--n-windows", type=int, default=2000)
    p.add_argument("--n-scenes", type=int, default=500)
    p.add_argument("--rk-steps", type=int, default=8)
    p.add_argument("--quick", action="store_true", help="tiny sizes for CI")
    args = p.parse_args(argv)
    if args.quick:
        args.d, args.n_train, args.seeds, args.step = 4, "200", "0,1", 20
        args.n_windows, args.n_scenes, args.rk_steps = 50, 20, 2
        train_flows.main(["--quick", "--runs-dir", args.runs_dir, "--out", args.out])
    setup_threads()
    path = Path(args.out) / "e4_shift.json"
    records = earlier_records(path, args, RESUME_OPTIONS)
    seen = {(r["model"], r["d"], r["n_train"], r["seed"], r["step"]) for r in records}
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
                state = plugin_state(clutter, training_data(clutter, n, seed), LEVELS)
                key = [stream_seed(clutter, "scene"), seed]
                rng = np.random.default_rng(key)
                rngs = {"target": rng, "ridge": np.random.default_rng(key + [1])}
                cov_hat, nu_hat = state["cov"], state.get("nu_hat")
                patch = patch_auroc(clutter, cov_hat, net, args, rngs)
                scene, nominal_ks = scene_auroc(
                    clutter, cov_hat, nu_hat, net, args, rng
                )
                records.append(
                    {"model": model, "d": args.d, "n_train": n, "seed": seed}
                    | {"step": args.step, "n_windows": args.n_windows}
                    | {"n_scenes": args.n_scenes}
                    | {"patch": patch, "scene": scene, "nominal_ks": nominal_ks}
                    | {"seconds": round(time.time() - start, 1)}
                )
                print(model, n, seed, records[-1]["seconds"], "s", flush=True)
                meta = {"options": describe_options(args), "doppler": DOPPLER}
                meta |= {"cells_per_window": N_CELLS, "cells_per_scene": SCENE_CELLS}
                meta |= {"contaminated_cells": N_CONTAMINATED, **machine_state()}
                write_json(path, {"meta": meta, "records": records})


if __name__ == "__main__":
    main(sys.argv[1:])

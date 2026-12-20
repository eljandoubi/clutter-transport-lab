"""Summary rows computed from the raw result files of the experiments."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats as sps

from .stats import clopper_pearson, t_interval

MODEL_ORDER = ("gauss", "k2", "k05")
BASELINES = {"gauss": "plugin_gauss", "k2": "plugin_compound", "k05": "plugin_compound"}


def _order(model: str) -> int:
    return MODEL_ORDER.index(model)


def pilot_rows(rows: list[dict], step: int) -> list[dict]:
    """Mean absolute log10 ratio over models and sizes per learning rate and width."""
    groups = defaultdict(list)
    for r in rows:
        if r["step"] == step:
            groups[(r["lr"], r["hidden"])].append(r["mean_abs_log10_ratio"])
    return [
        {"lr": lr, "hidden": hidden, "cells": len(v), "error": float(np.mean(v))}
        for (lr, hidden), v in sorted(groups.items())
    ]


def detector_counts(record: dict, detector: str, step: int | None):
    """Exceedance counts of one detector in an E1 or E2 record, or None."""
    if detector == "learned":
        return record["learned"].get(str(step))
    return record.get(detector)


def calibration_rows(records: list[dict], detectors, step: int) -> list[dict]:
    """Per model, n_train, detector and level: rates over seeds and coverage."""
    groups = defaultdict(list)
    for r in records:
        for det in detectors:
            counts = detector_counts(r, det, step)
            if counts is not None:
                groups[(r["model"], r["n_train"], det)].append((r, counts))
    rows = []
    for (model, n_train, det), items in sorted(
        groups.items(),
        key=lambda kv: (_order(kv[0][0]), kv[0][1], detectors.index(kv[0][2])),
    ):
        n_test = items[0][0]["n_test"]
        for i, level in enumerate(items[0][0]["levels"]):
            k = np.array([counts[i] for _, counts in items])
            lo, hi = clopper_pearson(k, n_test)
            rate = k / n_test
            rows.append(
                {
                    "model": model,
                    "n_train": n_train,
                    "detector": det,
                    "level": level,
                    "n_seeds": len(k),
                    "n_test": n_test,
                    "rate_mean": float(rate.mean()),
                    "ratio_mean": float(rate.mean() / level),
                    "ratio_min": float(rate.min() / level),
                    "ratio_max": float(rate.max() / level),
                    "covered": int(np.sum((lo <= level) & (level <= hi))),
                }
            )
    return rows


def log_ratio(count, n_test: int, level: float) -> float:
    """log10 of measured over nominal rate, with a half count to avoid zero."""
    return float(np.log10((count + 0.5) / n_test / level))


def paired_rows(records: list[dict], step: int) -> list[dict]:
    """Learned minus plug-in log-ratio per level, t interval over seeds."""
    groups = defaultdict(list)
    for r in records:
        groups[(r["model"], r["n_train"])].append(r)
    rows = []
    for (model, n_train), items in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1])
    ):
        baseline = BASELINES[model]
        n_test = items[0]["n_test"]
        for i, level in enumerate(items[0]["levels"]):
            diffs = [
                log_ratio(r["learned"][str(step)][i], n_test, level)
                - log_ratio(r[baseline][i], n_test, level)
                for r in items
            ]
            lo, hi = t_interval(diffs)
            rows.append(
                {
                    "model": model,
                    "n_train": n_train,
                    "baseline": baseline,
                    "level": level,
                    "n_seeds": len(diffs),
                    "diff_mean": float(np.mean(diffs)),
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return rows


def budget_rows(records: list[dict], optimum: dict, n_levels: int = 3) -> list[dict]:
    """Per model, n_train and step: mean log-ratio per level and held-out loss."""
    groups = defaultdict(list)
    for r in records:
        for step, counts in r["learned"].items():
            groups[(r["model"], r["n_train"], int(step))].append((r, counts, step))
    rows = []
    for (model, n_train, step), items in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1], kv[0][2])
    ):
        levels = items[0][0]["levels"]
        n_test = items[0][0]["n_test"]
        ratios = np.array(
            [
                [log_ratio(c[i], n_test, levels[i]) for i in range(len(levels))]
                for _, c, _ in items
            ]
        )
        loss = float(np.mean([r["fm_loss"][s] for r, _, s in items]))
        floor = optimum.get(model)
        rows.append(
            {
                "model": model,
                "n_train": n_train,
                "step": step,
                "n_seeds": len(items),
                "log10_ratio": ratios.mean(axis=0).tolist(),
                "mean_abs_error": float(np.abs(ratios[:, :n_levels]).mean()),
                "fm_loss": loss,
                "excess_loss": None if floor is None else loss - floor,
            }
        )
    return rows


def selected_rows(records: list[dict]) -> list[dict]:
    """Per model and n_train: rates at the checkpoint of lowest validation loss."""
    groups = defaultdict(list)
    for r in records:
        groups[(r["model"], r["n_train"])].append(r)
    rows = []
    for (model, n_train), items in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1])
    ):
        n_test, levels = items[0]["n_test"], np.array(items[0]["levels"])
        picks = [min(r["fm_loss"], key=r["fm_loss"].get) for r in items]
        counts = np.array([r["learned"][p] for r, p in zip(items, picks, strict=True)])
        lo, hi = clopper_pearson(counts, n_test)
        ratio = counts / n_test / levels
        rows.append(
            {
                "model": model,
                "n_train": n_train,
                "n_seeds": len(items),
                "selected_steps": [int(p) for p in picks],
                "ratio_mean": ratio.mean(axis=0).tolist(),
                "ratio_min": ratio.min(axis=0).tolist(),
                "ratio_max": ratio.max(axis=0).tolist(),
                "covered": np.sum((lo <= levels) & (levels <= hi), axis=0).tolist(),
            }
        )
    return rows


def loss_error_points(records: list[dict], model: str, n_levels: int = 3):
    """Held-out loss, mean absolute log-ratio and training size of every checkpoint."""
    losses, errors, sizes = [], [], []
    for r in records:
        if r["model"] != model:
            continue
        for step, counts in r["learned"].items():
            ratios = [
                log_ratio(counts[i], r["n_test"], r["levels"][i])
                for i in range(n_levels)
            ]
            losses.append(r["fm_loss"][step])
            errors.append(float(np.mean(np.abs(ratios))))
            sizes.append(r["n_train"])
    return np.array(losses), np.array(errors), np.array(sizes)


def loss_error_correlation(records: list[dict], model: str, n_levels: int = 3) -> dict:
    """Spearman correlation of held-out loss with the mean absolute log-ratio."""
    losses, errors, sizes = loss_error_points(records, model, n_levels)
    first = next(r for r in records if r["model"] == model)
    out = {
        "n_points": len(losses),
        "levels_used": first["levels"][:n_levels],
        "spearman_all": float(sps.spearmanr(losses, errors)[0]),
    }
    out["spearman_by_n_train"] = {
        int(n): float(sps.spearmanr(losses[sizes == n], errors[sizes == n])[0])
        for n in sorted(set(sizes.tolist()))
    }
    return out


def power_rows(records: list[dict]) -> list[dict]:
    """Per model, size, Doppler, detector, SNR and false-alarm rate: Pd over seeds."""
    groups = defaultdict(list)
    for r in records:
        for block in r["by_doppler"].values():
            for det, by_alpha in block["pd"].items():
                for ai, alpha in enumerate(r["alphas"]):
                    for si, snr in enumerate(r["snr_db"]):
                        key = (r["model"], r["n_train"], block["doppler"])
                        key += (det, alpha, snr)
                        groups[key].append((by_alpha[ai][si], block["pauc"][det][si]))
    rows = []
    for (model, n_train, doppler, det, alpha, snr), vals in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1:])
    ):
        pd = np.array([v[0] for v in vals])
        pauc = np.array([v[1] for v in vals])
        rows.append(
            {
                "model": model,
                "n_train": n_train,
                "doppler": doppler,
                "detector": det,
                "alpha": alpha,
                "snr_db": snr,
                "n_seeds": len(vals),
                "pd_mean": float(pd.mean()),
                "pd_min": float(pd.min()),
                "pd_max": float(pd.max()),
                "pauc_mean": float(pauc.mean()),
            }
        )
    return rows


def power_gap_rows(
    records: list[dict],
    detector: str = "learned_energy",
    reference: str = "oracle_energy",
) -> list[dict]:
    """Pd of a detector minus Pd of a reference per seed, with a t interval."""
    groups = defaultdict(list)
    for r in records:
        for block in r["by_doppler"].values():
            pd = block["pd"]
            for ai, alpha in enumerate(r["alphas"]):
                for si, snr in enumerate(r["snr_db"]):
                    key = (r["model"], r["n_train"], block["doppler"], alpha, snr)
                    groups[key].append(pd[detector][ai][si] - pd[reference][ai][si])
    rows = []
    for (model, n_train, doppler, alpha, snr), gaps in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1:])
    ):
        lo, hi = t_interval(gaps) if len(gaps) > 1 else (math.nan, math.nan)
        rows.append(
            {
                "model": model,
                "n_train": n_train,
                "doppler": doppler,
                "alpha": alpha,
                "snr_db": snr,
                "n_seeds": len(gaps),
                "gap_mean": float(np.mean(gaps)),
                "gap_min": float(np.min(gaps)),
                "gap_max": float(np.max(gaps)),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return rows


def false_alarm_rows(records: list[dict]) -> list[dict]:
    """Per model, size, detector and rate: E3 false alarms on the test stream."""
    groups = defaultdict(list)
    for r in records:
        for block in r["by_doppler"].values():
            for det, counts in block["false_alarms"].items():
                for ai, alpha in enumerate(r["alphas"]):
                    ratio = counts[ai] / r["n_test"] / alpha
                    groups[(r["model"], r["n_train"], det, alpha)].append(ratio)
    return [
        {
            "model": model,
            "n_train": n_train,
            "detector": det,
            "alpha": alpha,
            "n_values": len(ratios),
            "ratio_mean": float(np.mean(ratios)),
            "ratio_min": float(np.min(ratios)),
            "ratio_max": float(np.max(ratios)),
        }
        for (model, n_train, det, alpha), ratios in sorted(
            groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1:])
        )
    ]


def theory_gaps(records: list[dict]) -> list[dict]:
    """Largest gap over SNR and Doppler between oracle Pd and the closed form."""
    worst: dict[tuple, float] = {}
    for r in records:
        for det, by_alpha in r.get("theory", {}).items():
            for block in r["by_doppler"].values():
                for ai, alpha in enumerate(r["alphas"]):
                    measured = np.array(block["pd"][det][ai])
                    gap = np.abs(measured - np.array(by_alpha[ai]))
                    key = (det, alpha)
                    worst[key] = max(worst.get(key, 0.0), float(gap.max()))
    return [
        {"detector": det, "alpha": alpha, "max_abs_gap": gap}
        for (det, alpha), gap in sorted(worst.items())
    ]


def shift_rows(records: list[dict]) -> list[dict]:
    """Per model, n_train, kind, case and detector: AUROC over seeds."""
    groups = defaultdict(list)
    for r in records:
        for kind in ("patch", "scene"):
            for case, by_det in r[kind].items():
                for det, value in by_det.items():
                    groups[(r["model"], r["n_train"], kind, case, det)].append(value)
    rows = []
    for (model, n_train, kind, case, det), vals in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1:])
    ):
        rows.append(
            {
                "model": model,
                "n_train": n_train,
                "kind": kind,
                "case": case,
                "detector": det,
                "n_seeds": len(vals),
                "auroc_mean": float(np.mean(vals)),
                "auroc_min": float(np.min(vals)),
                "auroc_max": float(np.max(vals)),
            }
        )
    return rows


def nominal_ks_rows(records: list[dict]) -> list[dict]:
    """Per model, size and detector: E4 nominal-scene KS distance over seeds."""
    groups = defaultdict(list)
    for r in records:
        for det, value in r.get("nominal_ks", {}).items():
            groups[(r["model"], r["n_train"], det)].append(value)
    return [
        {
            "model": model,
            "n_train": n_train,
            "detector": det,
            "n_seeds": len(vals),
            "ks_mean": float(np.mean(vals)),
            "ks_min": float(np.min(vals)),
            "ks_max": float(np.max(vals)),
        }
        for (model, n_train, det), vals in sorted(
            groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1:])
        )
    ]


def density_rows(records: list[dict], step: int) -> tuple[list[dict], list[dict]]:
    """KL estimate of the flow density over seeds, and calibration of its statistics."""
    subset = [r for r in records if r["step"] == step]
    groups = defaultdict(list)
    for r in subset:
        groups[(r["model"], r["n_train"])].append(r)
    kl_rows = []
    for (model, n_train), items in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), kv[0][1])
    ):
        kl = np.array([r["kl_estimate"] for r in items])
        kl_rows.append(
            {
                "model": model,
                "n_train": n_train,
                "step": step,
                "n_seeds": len(items),
                "kl_mean": float(kl.mean()),
                "kl_min": float(kl.min()),
                "kl_max": float(kl.max()),
                "kl_se_mean": float(np.mean([r["kl_se"] for r in items])),
            }
        )
    return kl_rows, calibration_rows(subset, ("oracle", "latent", "density"), step)


def ablation_rows(records: list[dict], variants: list[str]) -> list[dict]:
    """Per model and variant: rate ratios over seeds at every level, held-out loss."""
    groups = defaultdict(list)
    for r in records:
        groups[(r["model"], r["variant"])].append(r)
    rows = []
    for (model, variant), items in sorted(
        groups.items(), key=lambda kv: (_order(kv[0][0]), variants.index(kv[0][1]))
    ):
        n_test, levels = items[0]["n_test"], np.array(items[0]["levels"])
        counts = np.array([r["learned"][str(r["step"])] for r in items])
        lo, hi = clopper_pearson(counts, n_test)
        ratio = counts / n_test / levels
        rows.append(
            {
                "model": model,
                "variant": variant,
                "n_seeds": len(items),
                "ratio_mean": ratio.mean(axis=0).tolist(),
                "ratio_min": ratio.min(axis=0).tolist(),
                "ratio_max": ratio.max(axis=0).tolist(),
                "covered": np.sum((lo <= levels) & (levels <= hi), axis=0).tolist(),
                "fm_loss": float(np.mean([r["fm_loss"] for r in items])),
            }
        )
    return rows

"""Print the markdown tables of every experiment and write CSV files and figures."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from clutter_transport.cli import write_json
from clutter_transport.summary import (
    MODEL_ORDER,
    ablation_rows,
    budget_rows,
    calibration_rows,
    density_rows,
    false_alarm_rows,
    loss_error_correlation,
    loss_error_points,
    nominal_ks_rows,
    paired_rows,
    pilot_rows,
    power_gap_rows,
    power_rows,
    selected_rows,
    shift_rows,
    theory_gaps,
)

DETECTORS_E1 = ("oracle", "learned", "plugin_gauss", "plugin_compound")
DETECTORS_E5 = ("oracle", "latent", "density")
LEVEL_NAMES = {0.1: "1e-1", 0.01: "1e-2", 0.001: "1e-3", 0.0001: "1e-4"}


def md_table(header, rows) -> str:
    """Render a GitHub markdown table."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def sig(x: float) -> str:
    """Format a ratio with three significant digits."""
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def span(lo: float, hi: float, digits: int | None = None) -> str:
    """Format a range, collapsing equal ends into one number."""
    if digits is None:
        a, b = sig(lo), sig(hi)
    else:
        a, b = f"{lo:.{digits}f}", f"{hi:.{digits}f}"
    return a if a == b else f"{a} to {b}"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def color_by_size(rows: list[dict]) -> dict:
    """One matplotlib colour per training size present in the rows."""
    return {n: f"C{i}" for i, n in enumerate(sorted({r["n_train"] for r in rows}))}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio_cell(r: dict) -> str:
    """Mean ratio, range over seeds and the number of seeds whose interval covers."""
    if r["covered"] is None:
        return sig(r["ratio_mean"])
    rng = span(r["ratio_min"], r["ratio_max"])
    return f"{sig(r['ratio_mean'])} ({rng}) {r['covered']}/{r['n_seeds']}"


def ratio_tables(rows: list[dict], detectors, title: str) -> list[str]:
    """One table per model: rows are n_train and detector, columns nominal levels."""
    text = []
    for model in MODEL_ORDER:
        sub = [r for r in rows if r["model"] == model]
        if not sub:
            continue
        levels = sorted({r["level"] for r in sub}, reverse=True)
        sizes = sorted({r["n_train"] for r in sub})
        table = []
        for n_train in sizes:
            for det in detectors:
                found = {
                    r["level"]: r
                    for r in sub
                    if r["n_train"] == n_train and r["detector"] == det
                }
                if det == "oracle" and n_train != sizes[0]:
                    continue  # the oracle does not depend on the training size
                if found:
                    label = "any" if det == "oracle" else n_train
                    table.append([label, det] + [ratio_cell(found[v]) for v in levels])
        header = ["n_train", "detector"] + [LEVEL_NAMES.get(v, str(v)) for v in levels]
        text.append(f"{title} {model}\n\n{md_table(header, table)}")
    return text


def expected_rows(data: dict) -> list[dict]:
    """Exact mean rate of the Gaussian plug-in, as rows without a spread."""
    rows = []
    for n_train, rates in data["meta"].get("plugin_expected_gauss", {}).items():
        for level, rate in zip(data["meta"]["levels"], rates, strict=True):
            ratio = rate / level
            rows.append(
                {"model": "gauss", "n_train": int(n_train), "detector": "plugin_exact"}
                | {"level": level, "ratio_mean": ratio, "ratio_min": ratio}
                | {"ratio_max": ratio, "covered": None, "n_seeds": None}
            )
    return rows


def signed_range(lo: float, hi: float) -> str:
    """Format a signed interval, collapsing equal ends into one number."""
    a, b = f"{lo:+.2f}", f"{hi:+.2f}"
    return a if a == b else f"{a} to {b}"


def paired_table(data: dict, step: int, out: Path) -> str:
    rows = paired_rows(data["records"], step)
    write_csv(out / "e1_paired.csv", rows)
    levels = sorted({r["level"] for r in rows}, reverse=True)
    table = []
    for model in MODEL_ORDER:
        for n_train in sorted({r["n_train"] for r in rows if r["model"] == model}):
            found = {
                r["level"]: r
                for r in rows
                if r["model"] == model and r["n_train"] == n_train
            }
            cells = [
                f"{c['diff_mean']:+.2f} ({signed_range(c['ci_low'], c['ci_high'])})"
                for c in (found[v] for v in levels)
            ]
            table.append([model, found[levels[0]]["baseline"], n_train] + cells)
    header = ["model", "baseline", "n_train"]
    header += [LEVEL_NAMES.get(v, str(v)) for v in levels]
    title = (
        "E1 learned minus plug-in, log10 of measured over nominal, paired over seeds"
    )
    return f"{title} (95 percent t interval over seeds)\n\n{md_table(header, table)}"


def pilot_table(data: dict, out: Path) -> str:
    """Mean absolute log10 ratio of the validation pilot at its last step."""
    step = max(r["step"] for r in data["rows"])
    rows = pilot_rows(data["rows"], step)
    write_csv(out / "pilot_summary.csv", [{"step": step} | r for r in rows])
    header = ["learning rate", "width", "cells", "mean abs log10 ratio"]
    table = [[r["lr"], r["hidden"], r["cells"], f"{r['error']:.3f}"] for r in rows]
    title = f"Pilot at {step} steps, mean over models and sizes"
    return f"{title}\n\n{md_table(header, table)}"


def e1_tables(data: dict, step: int, out: Path) -> list[str]:
    rows = calibration_rows(data["records"], DETECTORS_E1, step) + expected_rows(data)
    write_csv(out / "e1_calibration.csv", rows)
    title = "E1 measured over nominal false-alarm rate:"
    tables = ratio_tables(rows, DETECTORS_E1 + ("plugin_exact",), title)
    return tables + [paired_table(data, step, out)]


def e1_integration_table(data: dict) -> str:
    rows = []
    for r in data["rows"]:
        for k, v in r["by_steps"].items():
            rows.append(
                [r["model"], r["n_train"], k]
                + [f"{v['median_rel_error']:.1e}", f"{v['tail_max_rel_error']:.1e}"]
                + [v["counts"], r["reference_counts"]]
            )
    header = ["model", "n_train", "RK4 steps", "median error", "tail max error"]
    header += ["counts", "counts at 64 steps"]
    return "E1 integration check\n\n" + md_table(header, rows)


def correlation_table(corr: dict) -> str:
    """Spearman correlation of loss and error, pooled and within each training size."""
    sizes = sorted({n for c in corr.values() for n in c["spearman_by_n_train"]})
    levels = next(iter(corr.values()))["levels_used"]
    names = ", ".join(LEVEL_NAMES.get(v, str(v)) for v in levels)
    header = ["model", "pairs", "all sizes"] + [f"n_train {n}" for n in sizes]
    table = []
    for model, c in corr.items():
        within = [f"{c['spearman_by_n_train'][n]:.2f}" for n in sizes]
        table.append([model, c["n_points"], f"{c['spearman_all']:.2f}"] + within)
    title = "E2 Spearman correlation of held-out loss and mean absolute log10 ratio"
    return f"{title} over the levels {names}\n\n{md_table(header, table)}"


def e2_tables(data: dict, out: Path) -> list[str]:
    optimum = data["meta"].get("optimal_loss", {})
    rows = budget_rows(data["records"], optimum)
    flat = []
    for r in rows:
        row = {k: v for k, v in r.items() if k != "log10_ratio"}
        row |= {f"log10_ratio_{i}": x for i, x in enumerate(r["log10_ratio"])}
        flat.append(row)
    write_csv(out / "e2_budget.csv", flat)
    present = [m for m in MODEL_ORDER if any(r["model"] == m for r in data["records"])]
    corr = {m: loss_error_correlation(data["records"], m) for m in present}
    write_json(out / "e2_correlation.json", corr)
    names = [LEVEL_NAMES.get(v, str(v)) for v in data["records"][0]["levels"]]
    text = []
    for model in present:
        table = []
        for r in (r for r in rows if r["model"] == model):
            loss = r["fm_loss"] if r["excess_loss"] is None else r["excess_loss"]
            ratios = [f"{x:+.2f}" for x in r["log10_ratio"]]
            table.append([r["n_train"], r["step"]] + ratios + [f"{loss:.4f}"])
        loss_name = "excess loss" if model in optimum else "loss"
        header = ["n_train", "steps"] + [f"log10 ratio {n}" for n in names]
        text.append(f"E2 {model}\n\n{md_table(header + [loss_name], table)}")
    selected = selected_rows(data["records"])
    levels = data["records"][0]["levels"]
    flat = [
        {
            "model": r["model"],
            "n_train": r["n_train"],
            "level": level,
            "n_seeds": r["n_seeds"],
            "ratio_mean": r["ratio_mean"][i],
            "ratio_min": r["ratio_min"][i],
            "ratio_max": r["ratio_max"][i],
            "covered": r["covered"][i],
            "selected_steps": " ".join(str(s) for s in r["selected_steps"]),
        }
        for r in selected
        for i, level in enumerate(levels)
    ]
    write_csv(out / "e2_selected.csv", flat)
    table = []
    for r in selected:
        cells = [
            f"{sig(r['ratio_mean'][i])} "
            f"({span(r['ratio_min'][i], r['ratio_max'][i])}) "
            f"{r['covered'][i]}/{r['n_seeds']}"
            for i in range(len(names))
        ]
        steps = " ".join(str(s) for s in r["selected_steps"])
        table.append([r["model"], r["n_train"]] + cells + [steps])
    header = ["model", "n_train"] + names + ["steps picked per seed"]
    text.append(
        "E2 checkpoint of the lowest validation loss\n\n" + md_table(header, table)
    )
    text.append(correlation_table(corr))
    return text


def shown_dopplers(rows: list[dict]) -> list[float]:
    """The smallest Doppler of the sweep and 1.0, the two that get full tables."""
    values = sorted({r["doppler"] for r in rows})
    return sorted({values[0], 1.0} & set(values))


def gap_cell(r: dict) -> str:
    """Mean Pd gap over seeds with its t interval."""
    return f"{r['gap_mean']:+.3f} ({r['ci_low']:+.3f} to {r['ci_high']:+.3f})"


def false_alarm_table(rows: list[dict], n_train: int) -> str:
    """Realised over nominal false-alarm rate of E3: detectors by model and rate."""
    sub = [r for r in rows if r["n_train"] == n_train]
    alphas = sorted({r["alpha"] for r in sub}, reverse=True)
    columns = [
        (m, a) for m in MODEL_ORDER for a in alphas if any(r["model"] == m for r in sub)
    ]
    table = []
    for det in dict.fromkeys(r["detector"] for r in sub):
        by_column = {(r["model"], r["alpha"]): r for r in sub if r["detector"] == det}
        cells = [
            f"{sig(by_column[c]['ratio_mean'])} "
            f"({span(by_column[c]['ratio_min'], by_column[c]['ratio_max'])})"
            for c in columns
        ]
        table.append([det] + cells)
    header = ["detector"] + [f"{m} {a:g}" for m, a in columns]
    title = "E3 realised over nominal false-alarm rate on the test stream"
    return f"{title}, n_train={n_train}\n\n{md_table(header, table)}"


def e3_tables(data: dict, out: Path) -> list[str]:
    rows = power_rows(data["records"])
    write_csv(out / "e3_power.csv", rows)
    gaps = power_gap_rows(data["records"])
    write_csv(out / "e3_gap.csv", gaps)
    text = []
    for model in MODEL_ORDER:
        for n_train in sorted({r["n_train"] for r in rows if r["model"] == model}):
            sub = [r for r in rows if r["model"] == model and r["n_train"] == n_train]
            alpha = min(r["alpha"] for r in sub)
            snrs = sorted({r["snr_db"] for r in sub})
            for doppler in shown_dopplers(sub):
                table = []
                for det in dict.fromkeys(r["detector"] for r in sub):
                    cells = {
                        r["snr_db"]: r
                        for r in sub
                        if r["detector"] == det
                        and r["alpha"] == alpha
                        and r["doppler"] == doppler
                    }
                    pd = [f"{cells[s]['pd_mean']:.3f}" for s in snrs]
                    pauc = [
                        f"{cells[s]['pauc_mean']:.3f}" for s in snrs if s in (8, 12)
                    ]
                    table.append([det] + pd + pauc)
                header = ["detector"] + [f"{s} dB" for s in snrs]
                header += [f"pAUC at {s} dB" for s in snrs if s in (8, 12)]
                title = f"E3 {model} n_train={n_train}, Doppler {doppler:.2f}:"
                title += f" Pd at nominal rate {alpha:g}"
                text.append(f"{title}\n\n{md_table(header, table)}")
            mine = [g for g in gaps if (g["model"], g["n_train"]) == (model, n_train)]
            mine = [g for g in mine if g["alpha"] == alpha]
            table = []
            for doppler in sorted({g["doppler"] for g in mine}):
                cells = {g["snr_db"]: g for g in mine if g["doppler"] == doppler}
                table.append([f"{doppler:.2f}"] + [gap_cell(cells[s]) for s in snrs])
            header = ["Doppler"] + [f"{s} dB" for s in snrs]
            title = f"E3 {model} n_train={n_train}: Pd of learned_energy minus"
            title += f" oracle_energy at nominal rate {alpha:g} (95 percent t interval)"
            text.append(f"{title}\n\n{md_table(header, table)}")
    false_alarms = false_alarm_rows(data["records"])
    write_csv(out / "e3_false_alarm.csv", false_alarms)
    sizes = sorted({r["n_train"] for r in false_alarms})
    text += [false_alarm_table(false_alarms, n_train) for n_train in sizes]
    if theory := theory_gaps(data["records"]):
        header = ["detector", "false-alarm rate", "largest absolute gap"]
        table = [
            [g["detector"], f"{g['alpha']:g}", f"{g['max_abs_gap']:.4f}"]
            for g in theory
        ]
        title = "E3 oracle Pd against the closed form in Gaussian clutter"
        text.append(f"{title}\n\n{md_table(header, table)}")
    return text


def case_order(case: tuple[str, str]) -> tuple:
    """Patches before scenes, target cases by Doppler group then SNR, then the rest."""
    kind, name = case
    for group, prefix in enumerate(("target_", "ridge_")):
        if name.startswith(prefix):
            return (kind != "patch", group, int(name[len(prefix) : -len("db")]), name)
    return (kind != "patch", 2, 0, name)


def e4_tables(data: dict, out: Path) -> list[str]:
    rows = shift_rows(data["records"])
    write_csv(out / "e4_shift.csv", rows)
    nominal_rows = nominal_ks_rows(data["records"])
    write_csv(out / "e4_nominal_ks.csv", nominal_rows)
    nominal = {
        (r["model"], r["n_train"], r["detector"]): r["ks_mean"] for r in nominal_rows
    }
    text = []
    for model in MODEL_ORDER:
        for n_train in sorted({r["n_train"] for r in rows if r["model"] == model}):
            sub = [r for r in rows if r["model"] == model and r["n_train"] == n_train]
            cases = sorted(
                dict.fromkeys((r["kind"], r["case"]) for r in sub), key=case_order
            )
            table = []
            for det in dict.fromkeys(r["detector"] for r in sub):
                cells = {(r["kind"], r["case"]): r for r in sub if r["detector"] == det}
                values = [
                    f"{cells[c]['auroc_mean']:.3f}" if c in cells else "" for c in cases
                ]
                if nominal:
                    ks = nominal.get((model, n_train, det))
                    values.append("" if ks is None else f"{ks:.3f}")
                table.append([det] + values)
            header = ["detector"] + [f"{kind}: {case}" for kind, case in cases]
            if nominal:
                header.append("scene: nominal KS")
            title = f"E4 {model} n_train={n_train}: AUROC"
            text.append(f"{title}\n\n{md_table(header, table)}")
    return text


def e5_tables(data: dict, out: Path) -> list[str]:
    steps = sorted({r["step"] for r in data["records"]})
    kl_all, cal_all = [], []
    for step in steps:
        kl, cal = density_rows(data["records"], step)
        kl_all += kl
        cal_all += [r | {"step": step} for r in cal]
    write_csv(out / "e5_density.csv", kl_all)
    write_csv(out / "e5_density_calibration.csv", cal_all)
    table = [
        [r["model"], r["n_train"], r["step"], f"{r['kl_mean']:.3f}"]
        + [span(r["kl_min"], r["kl_max"], 3), f"{r['kl_se_mean']:.3f}"]
        for r in kl_all
    ]
    header = ["model", "n_train", "steps", "KL mean (nats)", "range over seeds"]
    text = ["E5 density error\n\n" + md_table(header + ["mean s.e."], table)]
    last = [r for r in cal_all if r["step"] == steps[-1]]
    text += ratio_tables(
        last, DETECTORS_E5, f"E5 steps={steps[-1]}, measured over nominal:"
    )
    return text


def e5_rk_table(data: dict, out: Path) -> str:
    """Divergence and log-density gap to the finest solver for each step count."""
    groups = defaultdict(list)
    for r in data["records"]:
        for steps, value in r["by_steps"].items():
            groups[(r["model"], r["n_train"], int(steps))].append(value)
    rows = []
    for (model, n_train, steps), items in sorted(
        groups.items(), key=lambda kv: (MODEL_ORDER.index(kv[0][0]), *kv[0][1:])
    ):
        shift = [v["kl_minus_finest"] for v in items]
        rows.append(
            {"model": model, "n_train": n_train, "rk_steps": steps}
            | {"n_seeds": len(items), "kl_mean": np.mean([v["kl"] for v in items])}
            | {"kl_minus_finest_mean": np.mean(shift)}
            | {"kl_minus_finest_min": min(shift), "kl_minus_finest_max": max(shift)}
            | {"mean_abs_diff": np.mean([v["mean_abs_diff"] for v in items])}
            | {"max_abs_diff": max(v["max_abs_diff"] for v in items)}
        )
    write_csv(out / "e5_rk_check.csv", rows)
    header = ["model", "n_train", "RK4 steps", "KL mean (nats)", "KL minus finest"]
    header += ["range over seeds", "mean abs gap", "max abs gap"]
    table = [
        [r["model"], r["n_train"], r["rk_steps"], f"{r['kl_mean']:.4f}"]
        + [f"{r['kl_minus_finest_mean']:+.4f}"]
        + [span(r["kl_minus_finest_min"], r["kl_minus_finest_max"], 4)]
        + [f"{r['mean_abs_diff']:.4f}", f"{r['max_abs_diff']:.4f}"]
        for r in rows
    ]
    return "E5 log-density against the RK4 step count\n\n" + md_table(header, table)


def e6_tables(data: dict, out: Path) -> list[str]:
    levels = data["records"][0]["levels"]
    rows = ablation_rows(data["records"], list(data["meta"]["variants"]))
    flat = []
    for r in rows:
        row = {k: v for k, v in r.items() if isinstance(v, (str, int, float))}
        for i, level in enumerate(levels):
            row[f"ratio_mean_{LEVEL_NAMES.get(level, level)}"] = r["ratio_mean"][i]
        flat.append(row)
    write_csv(out / "e6_ablation.csv", flat)
    text = []
    for model in MODEL_ORDER:
        table = []
        for r in (r for r in rows if r["model"] == model):
            cells = []
            for i in range(len(levels)):
                rng = span(r["ratio_min"][i], r["ratio_max"][i])
                cells.append(
                    f"{sig(r['ratio_mean'][i])} ({rng}) "
                    f"{r['covered'][i]}/{r['n_seeds']}"
                )
            table.append([r["variant"]] + cells + [f"{r['fm_loss']:.4f}"])
        if table:
            header = ["variant"] + [LEVEL_NAMES.get(v, str(v)) for v in levels]
            text.append(f"E6 {model}\n\n{md_table(header + ['held-out loss'], table)}")
    return text


def calibration_line(rows: list[dict], model: str, n_train: int, det: str) -> list:
    """Calibration rows of one detector, one model and size, sorted by level."""
    keep = (
        r
        for r in rows
        if (r["model"], r["n_train"], r["detector"]) == (model, n_train, det)
    )
    return sorted(keep, key=lambda r: r["level"])


def figures(results: Path, step: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e1 = load(results / "e1_calibration.json")
    if e1:
        detectors = ("learned", "plugin_gauss", "plugin_compound")
        rows = calibration_rows(e1["records"], detectors, step)
        colors = color_by_size(rows)
        largest = max(colors)
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
        for ax, model in zip(axes, MODEL_ORDER, strict=True):
            for n_train in colors:
                sub = calibration_line(rows, model, n_train, "learned")
                if sub:
                    mean = [r["ratio_mean"] for r in sub]
                    low = [r["ratio_mean"] - r["ratio_min"] for r in sub]
                    high = [r["ratio_max"] - r["ratio_mean"] for r in sub]
                    ax.errorbar(
                        [r["level"] for r in sub],
                        mean,
                        yerr=[low, high],
                        marker="o",
                        capsize=2,
                        lw=1,
                        color=colors[n_train],
                        label=f"learned n={n_train}",
                    )
            for det, style, color in (
                ("plugin_gauss", "--", "0.5"),
                ("plugin_compound", ":", "k"),
            ):
                sub = calibration_line(rows, model, largest, det)
                if sub:
                    ax.plot(
                        [r["level"] for r in sub],
                        [r["ratio_mean"] for r in sub],
                        style,
                        color=color,
                        marker="s",
                        ms=3,
                        label=f"{det} n={largest}",
                    )
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set(xscale="log", yscale="log", title=model)
            ax.set_xlabel("nominal false-alarm rate")
        axes[0].set_ylabel("measured / nominal")
        axes[0].legend(fontsize=6, loc="upper right")
        axes[2].legend(fontsize=6, loc="upper right")
        fig.tight_layout()
        fig.savefig(results / "fig_e1_calibration.png", dpi=110)
        plt.close(fig)
    e2 = load(results / "e2_budget.json")
    if e2:
        rows = budget_rows(e2["records"], e2["meta"].get("optimal_loss", {}))
        colors = color_by_size(rows)
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
        for ax, model in zip(axes, MODEL_ORDER, strict=True):
            for n_train in colors:
                sub = [
                    r for r in rows if (r["model"], r["n_train"]) == (model, n_train)
                ]
                if sub:
                    ax.plot(
                        [r["step"] for r in sub],
                        [r["log10_ratio"][2] for r in sub],
                        marker="o",
                        color=colors[n_train],
                        label=f"n={n_train}",
                    )
                    best = min(sub, key=lambda r: r["fm_loss"])
                    ax.plot(
                        best["step"],
                        best["log10_ratio"][2],
                        marker="*",
                        ms=13,
                        ls="",
                        color="k",
                        label="lowest mean loss" if n_train == min(colors) else None,
                    )
            ax.axhline(0.0, color="k", lw=0.8)
            ax.set(xscale="log", title=model)
            ax.set_xlabel("optimiser steps")
        axes[0].set_ylabel("log10 (measured / nominal) at 1e-3")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results / "fig_e2_budget.png", dpi=110)
        plt.close(fig)
        floors = e2["meta"].get("optimal_loss", {})
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
        for ax, model in zip(axes, MODEL_ORDER, strict=True):
            loss, error, size = loss_error_points(e2["records"], model)
            if not len(loss):
                continue
            floor = floors.get(model, loss.min() - 1e-3)
            for n_train, color in colors.items():
                keep = size == n_train
                ax.scatter(
                    loss[keep] - floor,
                    error[keep],
                    s=8,
                    color=color,
                    label=f"n={n_train}",
                )
            ax.set(xscale="log", yscale="log", title=model)
            ax.set_xlabel("held-out loss above the floor")
        axes[0].set_ylabel("mean |log10 (measured / nominal)|")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results / "fig_e2_loss_vs_error.png", dpi=110)
        plt.close(fig)
    e3 = load(results / "e3_power.json")
    if e3:
        rows = power_rows(e3["records"])
        shown = shown_dopplers(rows)
        alpha = min(r["alpha"] for r in rows)
        fig, axes = plt.subplots(
            len(shown), 3, figsize=(10, 3.3 * len(shown)), sharey=True, squeeze=False
        )
        for line, doppler in zip(axes, shown, strict=True):
            for ax, model in zip(line, MODEL_ORDER, strict=True):
                n_train = max(
                    (r["n_train"] for r in rows if r["model"] == model), default=0
                )
                for det in (
                    "oracle_mf",
                    "oracle_nmf",
                    "oracle_energy",
                    "learned_energy",
                ):
                    sub = [
                        r
                        for r in rows
                        if (r["model"], r["n_train"], r["doppler"], r["detector"])
                        == (model, n_train, doppler, det)
                        and r["alpha"] == alpha
                    ]
                    if sub:
                        ax.plot(
                            [r["snr_db"] for r in sub],
                            [r["pd_mean"] for r in sub],
                            marker="o",
                            label=det,
                        )
                ax.set_title(f"{model}, n={n_train}, Doppler {doppler:.2f}")
                ax.set_xlabel("SNR (dB)")
            line[0].set_ylabel(f"Pd at nominal rate {alpha:g}")
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results / "fig_e3_power.png", dpi=110)
        plt.close(fig)


def latest_step(results: Path) -> int:
    """Largest checkpoint step in the E1 records, the default step of the tables."""
    data = load(results / "e1_calibration.json")
    if not data:
        return 32000
    return max(int(s) for r in data["records"] for s in r["learned"])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--step", type=int, help="E1 checkpoint (default: the largest)")
    p.add_argument("--figures", action="store_true")
    args = p.parse_args(argv)
    results = Path(args.results)
    step = latest_step(results) if args.step is None else args.step
    tables = results / "tables"
    blocks = []
    if data := load(results / "pilot_validation.json"):
        blocks.append(pilot_table(data, tables))
    if data := load(results / "e1_calibration.json"):
        blocks += e1_tables(data, step, tables)
    if data := load(results / "e1_integration.json"):
        blocks.append(e1_integration_table(data))
    if data := load(results / "e2_budget.json"):
        blocks += e2_tables(data, tables)
    if data := load(results / "e3_power.json"):
        blocks += e3_tables(data, tables)
    if data := load(results / "e4_shift.json"):
        blocks += e4_tables(data, tables)
    if data := load(results / "e5_density.json"):
        blocks += e5_tables(data, tables)
    if data := load(results / "e5_rk_check.json"):
        blocks.append(e5_rk_table(data, tables))
    if data := load(results / "e6_ablation.json"):
        blocks += e6_tables(data, tables)
    text = "\n\n".join(blocks) + "\n"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "tables.md").write_text(text)
    print(text)
    if args.figures:
        figures(results, step)


if __name__ == "__main__":
    main(sys.argv[1:])

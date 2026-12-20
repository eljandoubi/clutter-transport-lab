"""Print the markdown tables of every experiment and write CSV files and figures."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from clutter_transport.cli import write_json
from clutter_transport.summary import (
    MODEL_ORDER,
    ablation_rows,
    budget_rows,
    calibration_rows,
    density_rows,
    loss_error_correlation,
    loss_error_points,
    power_rows,
    selected_rows,
    shift_rows,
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


def span(lo: float, hi: float, digits: int = 2) -> str:
    """Format a range, collapsing equal ends into one number."""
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
        return f"{r['ratio_mean']:.2f}"
    rng = span(r["ratio_min"], r["ratio_max"])
    return f"{r['ratio_mean']:.2f} ({rng}) {r['covered']}/{r['n_seeds']}"


def ratio_tables(rows: list[dict], detectors, title: str) -> list[str]:
    """One table per model: rows are n_train and detector, columns nominal levels."""
    text = []
    for model in MODEL_ORDER:
        sub = [r for r in rows if r["model"] == model]
        if not sub:
            continue
        levels = sorted({r["level"] for r in sub}, reverse=True)
        table = []
        for n_train in sorted({r["n_train"] for r in sub}):
            for det in detectors:
                found = {
                    r["level"]: r
                    for r in sub
                    if r["n_train"] == n_train and r["detector"] == det
                }
                if found:
                    table.append(
                        [n_train, det] + [ratio_cell(found[v]) for v in levels]
                    )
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


def e1_tables(data: dict, step: int, out: Path) -> list[str]:
    rows = calibration_rows(data["records"], DETECTORS_E1, step) + expected_rows(data)
    write_csv(out / "e1_calibration.csv", rows)
    title = "E1 measured over nominal false-alarm rate:"
    return ratio_tables(rows, DETECTORS_E1 + ("plugin_exact",), title)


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
    flat = [{k: v for k, v in r.items() if not isinstance(v, list)} for r in selected]
    write_csv(out / "e2_selected.csv", flat)
    table = []
    for r in selected:
        cells = [
            f"{r['ratio_mean'][i]:.2f} ({span(r['ratio_min'][i], r['ratio_max'][i])}) "
            f"{r['covered'][i]}/{r['n_seeds']}"
            for i in range(len(names))
        ]
        steps = " ".join(str(s) for s in r["selected_steps"])
        table.append([r["model"], r["n_train"]] + cells + [steps])
    header = ["model", "n_train"] + names + ["steps picked per seed"]
    text.append(
        "E2 checkpoint of the lowest validation loss\n\n" + md_table(header, table)
    )
    text.append(
        "E2 rank correlation of loss and error\n\n" + json.dumps(corr, indent=1)
    )
    return text


def e3_tables(data: dict, out: Path) -> list[str]:
    rows = power_rows(data["records"])
    write_csv(out / "e3_power.csv", rows)
    text = []
    for model in MODEL_ORDER:
        for n_train in sorted({r["n_train"] for r in rows if r["model"] == model}):
            sub = [r for r in rows if r["model"] == model and r["n_train"] == n_train]
            alpha = min(r["alpha"] for r in sub)
            snrs = sorted({r["snr_db"] for r in sub})
            table = []
            for det in dict.fromkeys(r["detector"] for r in sub):
                cells = {
                    r["snr_db"]: r
                    for r in sub
                    if r["detector"] == det and r["alpha"] == alpha
                }
                pd = [f"{cells[s]['pd_mean']:.3f}" for s in snrs]
                table.append([det] + pd + [f"{cells[snrs[-1]]['pauc_mean']:.3f}"])
            header = ["detector"] + [f"{s} dB" for s in snrs] + ["pAUC at 24 dB"]
            title = f"E3 {model} n_train={n_train}: Pd at measured Pfa {alpha:g}"
            text.append(f"{title}\n\n{md_table(header, table)}")
    return text


def e4_tables(data: dict, out: Path) -> list[str]:
    rows = shift_rows(data["records"])
    write_csv(out / "e4_shift.csv", rows)
    text = []
    for model in MODEL_ORDER:
        for n_train in sorted({r["n_train"] for r in rows if r["model"] == model}):
            sub = [r for r in rows if r["model"] == model and r["n_train"] == n_train]
            cases = list(dict.fromkeys((r["kind"], r["case"]) for r in sub))
            table = []
            for det in dict.fromkeys(r["detector"] for r in sub):
                cells = {(r["kind"], r["case"]): r for r in sub if r["detector"] == det}
                values = [
                    f"{cells[c]['auroc_mean']:.3f}" if c in cells else "" for c in cases
                ]
                table.append([det] + values)
            header = ["detector"] + [f"{kind}: {case}" for kind, case in cases]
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
                    f"{r['ratio_mean'][i]:.2f} ({rng}) {r['covered'][i]}/{r['n_seeds']}"
                )
            table.append([r["variant"]] + cells + [f"{r['fm_loss']:.4f}"])
        if table:
            header = ["variant"] + [LEVEL_NAMES.get(v, str(v)) for v in levels]
            text.append(f"E6 {model}\n\n{md_table(header + ['held-out loss'], table)}")
    return text


def figures(results: Path, step: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e1 = load(results / "e1_calibration.json")
    if e1:
        rows = calibration_rows(e1["records"], ("learned", "plugin_gauss"), step)
        colors = color_by_size(rows)
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
        for ax, model in zip(axes, MODEL_ORDER, strict=True):
            for n_train in colors:
                for det, style in (("learned", "-"), ("plugin_gauss", "--")):
                    sub = sorted(
                        (
                            r
                            for r in rows
                            if (r["model"], r["n_train"], r["detector"])
                            == (model, n_train, det)
                        ),
                        key=lambda r: r["level"],
                    )
                    if sub:
                        ax.plot(
                            [r["level"] for r in sub],
                            [r["ratio_mean"] for r in sub],
                            style,
                            color=colors[n_train],
                            marker="o",
                            label=f"{det} n={n_train}",
                        )
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set(xscale="log", yscale="log", title=model)
            ax.set_xlabel("nominal false-alarm rate")
        axes[0].set_ylabel("measured / nominal")
        axes[0].legend(fontsize=6)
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
                ax.scatter(loss[keep] - floor, error[keep], s=8, color=color)
            ax.set(xscale="log", yscale="log", title=model)
            ax.set_xlabel("held-out loss above the floor")
        axes[0].set_ylabel("mean |log10 (measured / nominal)|")
        fig.tight_layout()
        fig.savefig(results / "fig_e2_loss_vs_error.png", dpi=110)
        plt.close(fig)
    e3 = load(results / "e3_power.json")
    if e3:
        rows = power_rows(e3["records"])
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
        for ax, model in zip(axes, MODEL_ORDER, strict=True):
            n_train = max(
                (r["n_train"] for r in rows if r["model"] == model), default=0
            )
            alpha = min((r["alpha"] for r in rows), default=0)
            for det in (
                "oracle_mf",
                "oracle_energy",
                "plugin_energy",
                "learned_energy",
            ):
                sub = [
                    r
                    for r in rows
                    if (r["model"], r["n_train"], r["detector"], r["alpha"])
                    == (model, n_train, det, alpha)
                ]
                if sub:
                    ax.plot(
                        [r["snr_db"] for r in sub],
                        [r["pd_mean"] for r in sub],
                        marker="o",
                        label=det,
                    )
            ax.set_title(f"{model}, n={n_train}")
            ax.set_xlabel("SNR (dB)")
        axes[0].set_ylabel(f"Pd at measured Pfa {alpha:g}")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results / "fig_e3_power.png", dpi=110)
        plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--step", type=int, default=32000)
    p.add_argument("--figures", action="store_true")
    args = p.parse_args(argv)
    results = Path(args.results)
    tables = results / "tables"
    blocks = []
    if data := load(results / "e1_calibration.json"):
        blocks += e1_tables(data, args.step, tables)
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
    if data := load(results / "e6_ablation.json"):
        blocks += e6_tables(data, tables)
    text = "\n\n".join(blocks) + "\n"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "tables.md").write_text(text)
    print(text)
    if args.figures:
        figures(results, args.step)


if __name__ == "__main__":
    main(sys.argv[1:])

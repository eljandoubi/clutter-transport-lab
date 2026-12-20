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
    budget_rows,
    calibration_rows,
    loss_error_correlation,
    power_rows,
    shift_rows,
)

DETECTORS_E1 = ("oracle", "learned", "plugin_gauss", "plugin_compound")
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


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def e1_tables(data: dict, step: int, out: Path) -> list[str]:
    rows = calibration_rows(data["records"], DETECTORS_E1, step)
    write_csv(out / "e1_calibration.csv", rows)
    text = []
    for model in MODEL_ORDER:
        sub = [r for r in rows if r["model"] == model]
        if not sub:
            continue
        levels = sorted({r["level"] for r in sub}, reverse=True)
        table = []
        for n_train in sorted({r["n_train"] for r in sub}):
            for det in DETECTORS_E1:
                cells = [
                    r for r in sub if r["n_train"] == n_train and r["detector"] == det
                ]
                if not cells:
                    continue
                by_level = {r["level"]: r for r in cells}
                table.append(
                    [n_train, det]
                    + [
                        f"{by_level[v]['ratio_mean']:.2f} "
                        f"({span(by_level[v]['ratio_min'], by_level[v]['ratio_max'])}) "
                        f"{by_level[v]['covered']}/{by_level[v]['n_seeds']}"
                        for v in levels
                    ]
                )
        header = ["n_train", "detector"] + [LEVEL_NAMES.get(v, str(v)) for v in levels]
        text.append(
            f"E1 {model}: measured over nominal rate\n\n{md_table(header, table)}"
        )
    return text


def e1_integration_table(data: dict) -> str:
    rows = []
    for r in data["rows"]:
        for k, v in r["by_steps"].items():
            rows.append(
                [r["model"], r["n_train"], k, f"{v['median_rel_error']:.1e}"]
                + [f"{v['tail_max_rel_error']:.1e}", v["counts"], r["reference_counts"]]
            )
    header = ["model", "n_train", "RK4 steps", "median error", "tail max error"]
    header += ["counts", "counts at 64 steps"]
    return "E1 integration check\n\n" + md_table(header, rows)


def e2_tables(data: dict, out: Path) -> list[str]:
    optimum = data["meta"].get("optimal_loss", {})
    rows = budget_rows(data["records"], optimum)
    csv_rows = [
        {k: v for k, v in r.items() if k != "log10_ratio"}
        | {f"log10_ratio_{i}": x for i, x in enumerate(r["log10_ratio"])}
        for r in rows
    ]
    write_csv(out / "e2_budget.csv", csv_rows)
    corr = {
        m: loss_error_correlation(data["records"], m)
        for m in MODEL_ORDER
        if any(r["model"] == m for r in data["records"])
    }
    write_json(out / "e2_correlation.json", corr)
    text = []
    for model in MODEL_ORDER:
        sub = [r for r in rows if r["model"] == model]
        if not sub:
            continue
        table = []
        for r in sub:
            loss = r["excess_loss"] if r["excess_loss"] is not None else r["fm_loss"]
            table.append(
                [r["n_train"], r["step"]]
                + [f"{x:+.2f}" for x in r["log10_ratio"]]
                + [f"{loss:.4f}"]
            )
        names = [LEVEL_NAMES.get(v, str(v)) for v in data["records"][0]["levels"]]
        loss_name = "excess loss" if model in optimum else "loss"
        header = (
            ["n_train", "steps"] + [f"log10 ratio {n}" for n in names] + [loss_name]
        )
        text.append(f"E2 {model}\n\n{md_table(header, table)}")
    text.append(
        "E2 rank correlation of loss and calibration error\n\n"
        + json.dumps(corr, indent=1)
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
                table.append(
                    [det]
                    + [f"{cells[s]['pd_mean']:.3f}" for s in snrs]
                    + [f"{cells[snrs[-1]]['pauc_mean']:.3f}"]
                )
            header = ["detector"] + [f"{s} dB" for s in snrs] + ["pAUC"]
            text.append(
                f"E3 {model} n_train={n_train}: Pd at measured Pfa {alpha:g}\n\n"
                + md_table(header, table)
            )
    return text


def e4_tables(data: dict, out: Path) -> list[str]:
    rows = shift_rows(data["records"])
    write_csv(out / "e4_shift.csv", rows)
    text = []
    for model in MODEL_ORDER:
        for n_train in sorted({r["n_train"] for r in rows if r["model"] == model}):
            sub = [r for r in rows if r["model"] == model and r["n_train"] == n_train]
            cases = list(dict.fromkeys((r["kind"], r["case"]) for r in sub))
            dets = list(dict.fromkeys(r["detector"] for r in sub))
            table = []
            for det in dets:
                cells = {(r["kind"], r["case"]): r for r in sub if r["detector"] == det}
                table.append(
                    [det]
                    + [
                        f"{cells[c]['auroc_mean']:.3f}" if c in cells else ""
                        for c in cases
                    ]
                )
            header = ["detector"] + [f"{k}: {c}" for k, c in cases]
            text.append(
                f"E4 {model} n_train={n_train}: AUROC\n\n" + md_table(header, table)
            )
    return text


def figures(results: Path, step: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e1 = load(results / "e1_calibration.json")
    if e1:
        rows = calibration_rows(e1["records"], ("learned", "plugin_gauss"), step)
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
        for ax, model in zip(axes, MODEL_ORDER, strict=True):
            for n_train, color in zip(
                (1000, 10000, 100000), ("C0", "C1", "C2"), strict=True
            ):
                for det, style in (("learned", "-"), ("plugin_gauss", "--")):
                    sub = sorted(
                        (
                            r
                            for r in rows
                            if r["model"] == model
                            and r["n_train"] == n_train
                            and r["detector"] == det
                        ),
                        key=lambda r: r["level"],
                    )
                    if sub:
                        ax.plot(
                            [r["level"] for r in sub],
                            [r["ratio_mean"] for r in sub],
                            style,
                            color=color,
                            marker="o",
                            label=f"{det} n={n_train}",
                        )
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(model)
            ax.set_xlabel("nominal false-alarm rate")
        axes[0].set_ylabel("measured / nominal")
        axes[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(results / "fig_e1_calibration.png", dpi=110)
        plt.close(fig)
    e2 = load(results / "e2_budget.json")
    if e2:
        rows = budget_rows(e2["records"], e2["meta"].get("optimal_loss", {}))
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
        for ax, model in zip(axes, MODEL_ORDER, strict=True):
            for n_train, color in zip(
                (1000, 10000, 100000), ("C0", "C1", "C2"), strict=True
            ):
                sub = [
                    r for r in rows if r["model"] == model and r["n_train"] == n_train
                ]
                if sub:
                    ax.plot(
                        [r["step"] for r in sub],
                        [r["log10_ratio"][2] for r in sub],
                        marker="o",
                        color=color,
                        label=f"n={n_train}",
                    )
            ax.axhline(0.0, color="k", lw=0.8)
            ax.set_xscale("log")
            ax.set_title(model)
            ax.set_xlabel("optimiser steps")
        axes[0].set_ylabel("log10 (measured / nominal) at 1e-3")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(results / "fig_e2_budget.png", dpi=110)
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
    text = "\n\n".join(blocks) + "\n"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "tables.md").write_text(text)
    print(text)
    if args.figures:
        figures(results, args.step)


if __name__ == "__main__":
    main(sys.argv[1:])

"""Small helpers shared by the experiment scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch


def csv_ints(text: str) -> list[int]:
    """Parse '1,2,3' into [1, 2, 3]."""
    return [int(v) for v in text.split(",") if v]


def csv_floats(text: str) -> list[float]:
    """Parse '0.5,1e-3' into floats."""
    return [float(v) for v in text.split(",") if v]


def csv_strings(text: str) -> list[str]:
    """Parse 'a,b' into ['a', 'b']."""
    return [v for v in text.split(",") if v]


def setup_threads(n: int = 4) -> None:
    """Limit the number of CPU threads used by torch."""
    torch.set_num_threads(n)


def machine_state() -> dict:
    """Load average at the time of a run, stored next to timings."""
    return {"load_average_1min": round(os.getloadavg()[0], 2)}


def describe_options(args) -> dict:
    """Parsed command-line options for the result files, without folder paths."""
    return {k: v for k, v in vars(args).items() if k not in ("runs_dir", "out")}


def earlier_records(path: Path, args, names: tuple[str, ...]) -> list[dict]:
    """Records already in a result file; refuse a file written with other options."""
    if not path.exists():
        return []
    saved = json.loads(path.read_text())
    stored = saved["meta"]["options"]
    changed = {
        n: (stored.get(n), getattr(args, n))
        for n in names
        if stored.get(n) != getattr(args, n)
    }
    if changed:
        raise ValueError(f"{path.name} was written with other options: {changed}")
    return saved["records"]


def write_json(path: str | Path, payload) -> Path:
    """Write a JSON file, creating the folder, and print its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")
    print(path)
    return path

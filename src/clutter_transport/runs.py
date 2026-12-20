"""Model registry, training streams and checkpointed training runs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from .clutter import Clutter, to_real
from .flow import save_net, train_flow

TEXTURES = {"gauss": None, "k2": 2.0, "k05": 0.5}
MODEL_CODE = {"gauss": 0, "k2": 1, "k05": 2}
RHO = 0.8
STREAM_BASE = {
    "test": 10_000,
    "validation": 20_000,
    "target": 30_000,
    "scene": 40_000,
    "calibration": 50_000,
}


def make_clutter(name: str, d: int, rho: float = RHO) -> Clutter:
    """Clutter model by name: gauss, k2 (nu = 2) or k05 (nu = 0.5)."""
    return Clutter(d=d, rho=rho, nu=TEXTURES[name])


def training_data(clutter: Clutter, n: int, seed: int) -> np.ndarray:
    """Complex training sample of size n, one stream per (seed, n, model, d)."""
    rng = np.random.default_rng([seed, n, clutter.d, MODEL_CODE[clutter.name]])
    return clutter.sample(n, rng)


def stream_seed(clutter: Clutter, kind: str) -> int:
    """Seed of a hold-out stream; models can share one when d differs by 10 or 20."""
    return STREAM_BASE[kind] + 10 * MODEL_CODE[clutter.name] + clutter.d


def holdout(clutter: Clutter, n: int, kind: str) -> np.ndarray:
    """First n vectors of the hold-out stream, as float32 real vectors."""
    parts = list(clutter.chunks(n, stream_seed(clutter, kind)))
    return to_real(np.concatenate(parts)).astype(np.float32)


def checkpoint_path(
    runs_dir: Path, clutter: Clutter, n: int, seed: int, step: int, tag: str = ""
) -> Path:
    """File holding the EMA weights of one run after a number of steps."""
    name = f"{clutter.name}_d{clutter.d}_n{n}_s{seed}_t{step}{tag}.pt"
    return Path(runs_dir) / name


def train_run(
    clutter: Clutter,
    n: int,
    seed: int,
    steps: list[int],
    runs_dir: Path,
    tag: str = "",
    **train_kwargs,
) -> dict:
    """Train one flow and save its weights at each listed step; skip a finished run."""
    steps = sorted(steps)
    paths = {s: checkpoint_path(runs_dir, clutter, n, seed, s, tag) for s in steps}
    log_path = paths[steps[-1]].with_suffix(".json")
    if log_path.exists() and all(p.exists() for p in paths.values()):
        info = json.loads(log_path.read_text())
        if info["options"] != json.loads(json.dumps(train_kwargs)):
            raise ValueError(f"{log_path.name} was trained with {info['options']}")
        return info
    Path(runs_dir).mkdir(parents=True, exist_ok=True)
    data = to_real(training_data(clutter, n, seed)).astype(np.float32)
    start = time.time()
    _, log = train_flow(
        data,
        steps[-1],
        seed=seed,
        checkpoints=tuple(steps),
        on_checkpoint=lambda step, net: save_net(net, paths[step]),
        **train_kwargs,
    )
    info = {
        "model": clutter.name,
        "d": clutter.d,
        "n_train": n,
        "seed": seed,
        "steps": steps,
        "options": dict(train_kwargs),
        "loss_every_100_steps": [round(v, 5) for v in log],
        "seconds": round(time.time() - start, 1),
        "load_average": round(os.getloadavg()[0], 2),
    }
    log_path.write_text(json.dumps(info))
    return info

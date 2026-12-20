"""Velocity network, flow-matching training and RK4 maps between data and reference."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

# A real reference coordinate has variance 1/2: |z_k|^2 has mean 1 per complex cell.
REF_VARIANCE = 0.5

Field = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class VelocityNet(nn.Module):
    """MLP velocity field v(x, t) with sinusoidal time features."""

    def __init__(self, dim: int, hidden: int = 128, layers: int = 3, n_freq: int = 8):
        super().__init__()
        self.dim, self.hidden, self.layers, self.n_freq = dim, hidden, layers, n_freq
        freqs = 2 * math.pi * torch.arange(1, n_freq + 1, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        widths = [dim + 1 + 2 * n_freq] + [hidden] * layers
        blocks: list[nn.Module] = []
        for a, b in zip(widths[:-1], widths[1:], strict=True):
            blocks += [nn.Linear(a, b), nn.SiLU()]
        blocks.append(nn.Linear(hidden, dim))
        self.body = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            angle = t * self.freqs
            row = torch.cat([t.reshape(1), torch.sin(angle), torch.cos(angle)])
            feats = torch.cat([x, row.expand(x.shape[0], -1)], dim=1)
        else:
            angle = t[:, None] * self.freqs
            feats = torch.cat(
                [x, t[:, None], torch.sin(angle), torch.cos(angle)], dim=1
            )
        return self.body(feats)


def save_net(net: VelocityNet, path: Path) -> None:
    """Write the weights and the architecture to a small file."""
    meta = {k: getattr(net, k) for k in ("dim", "hidden", "layers", "n_freq")}
    torch.save({**meta, "state": net.state_dict()}, path)


def load_net(path: Path) -> VelocityNet:
    """Read a network written by save_net."""
    ckpt = torch.load(path, weights_only=True)
    net = VelocityNet(ckpt["dim"], ckpt["hidden"], ckpt["layers"], ckpt["n_freq"])
    net.load_state_dict(ckpt["state"])
    return net.eval()


def fm_loss(
    field: Field, x1: torch.Tensor, z: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    """Mean over the batch of |v(x_t, t) - (x1 - z)|^2 on the linear path z to x1."""
    tt = t[:, None]
    xt = (1.0 - tt) * z + tt * x1
    return ((field(xt, t) - (x1 - z)) ** 2).sum(dim=1).mean()


def reorder_by_optimal_assignment(z: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Permute z so that row i is the minibatch optimal-transport partner of x1[i]."""
    cost = torch.cdist(z, x1).pow(2).numpy()
    rows, cols = linear_sum_assignment(cost)
    order = np.empty_like(cols)
    order[cols] = rows
    return z[torch.from_numpy(order)]


def train_flow(
    data: np.ndarray,
    steps: int,
    *,
    hidden: int = 128,
    layers: int = 3,
    batch: int = 512,
    lr: float = 1e-3,
    warmup: int = 100,
    ema_decay: float = 0.999,
    coupling: str = "independent",
    seed: int = 0,
    checkpoints: tuple[int, ...] = (),
    on_checkpoint: Callable[[int, VelocityNet], None] | None = None,
) -> tuple[VelocityNet, list[float]]:
    """Train a velocity net by flow matching; returns the EMA net and a loss log."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x_all = torch.as_tensor(data, dtype=torch.float32)
    n, dim = x_all.shape
    net = VelocityNet(dim, hidden, layers)
    ema = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    ref_std = math.sqrt(REF_VARIANCE)
    log: list[float] = []
    running = 0.0
    for step in range(1, steps + 1):
        x1 = x_all[torch.randint(0, n, (batch,), generator=gen)]
        z = torch.randn(batch, dim, generator=gen) * ref_std
        t = torch.rand(batch, generator=gen)
        if coupling == "ot":
            z = reorder_by_optimal_assignment(z, x1)
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, step / warmup)
        loss = fm_loss(net, x1, z, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        decay = min(ema_decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), net.parameters(), strict=True):
                p_ema.lerp_(p, 1.0 - decay)
        running += loss.item()
        if step % 100 == 0:
            log.append(running / 100)
            running = 0.0
        if on_checkpoint is not None and step in checkpoints:
            on_checkpoint(step, ema)
    return ema.eval(), log


@torch.no_grad()
def heldout_fm_loss(net: Field, x1: torch.Tensor, seed: int = 0, chunk: int = 65536):
    """Flow-matching loss on held-out data with the same noise for every net."""
    gen = torch.Generator().manual_seed(seed)
    total = 0.0
    for start in range(0, len(x1), chunk):
        xb = x1[start : start + chunk]
        z = torch.randn(xb.shape, generator=gen) * math.sqrt(REF_VARIANCE)
        t = torch.rand(len(xb), generator=gen)
        total += fm_loss(net, xb, z, t).item() * len(xb)
    return total / len(x1)


def gaussian_optimal_loss(cov: np.ndarray, nodes: int = 64) -> float:
    """Smallest flow-matching loss for N(0, cov) data and the isotropic reference."""
    dim = cov.shape[0]
    c0 = REF_VARIANCE * np.eye(dim)
    ts, ws = np.polynomial.legendre.leggauss(nodes)
    total = 0.0
    for t, w in zip(0.5 * (ts + 1.0), 0.5 * ws, strict=True):
        cross = t * cov - (1.0 - t) * c0
        cov_t = (1.0 - t) ** 2 * c0 + t**2 * cov
        explained = np.trace(cross @ np.linalg.solve(cov_t, cross.T))
        total += w * (np.trace(c0 + cov) - explained)
    return float(total)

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
    if coupling not in ("independent", "ot"):
        raise ValueError(f"coupling must be 'independent' or 'ot', not {coupling!r}")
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


def gaussian_optimal_field(cov: np.ndarray) -> Field:
    """Closed-form optimal velocity for N(0, cov) data and the isotropic reference."""
    c1 = torch.as_tensor(cov, dtype=torch.float32)
    c0 = REF_VARIANCE * torch.eye(c1.shape[0])

    def field(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tt = t.reshape(-1, 1, 1) if t.ndim else t
        cross = tt * c1 - (1.0 - tt) * c0
        cov_t = (1.0 - tt) ** 2 * c0 + tt**2 * c1
        if t.ndim:
            return (cross @ torch.linalg.solve(cov_t, x.unsqueeze(-1))).squeeze(-1)
        return (cross @ torch.linalg.solve(cov_t, x.T)).T

    return field


def _stage_time(value: float, like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(value, dtype=like.dtype)


@torch.no_grad()
def integrate(
    field: Field, x: torch.Tensor, t_start: float, t_end: float, steps: int
) -> torch.Tensor:
    """Fixed-step RK4 for dx/dt = field(x, t) from t_start to t_end."""
    h = (t_end - t_start) / steps
    t = t_start
    for _ in range(steps):
        k1 = field(x, _stage_time(t, x))
        k2 = field(x + 0.5 * h * k1, _stage_time(t + 0.5 * h, x))
        k3 = field(x + 0.5 * h * k2, _stage_time(t + 0.5 * h, x))
        k4 = field(x + h * k3, _stage_time(t + h, x))
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    return x


def to_reference(field: Field, x: torch.Tensor, steps: int) -> torch.Tensor:
    """Map data to the reference space by integrating from t = 1 to t = 0."""
    return integrate(field, x, 1.0, 0.0, steps)


def to_data(field: Field, z: torch.Tensor, steps: int) -> torch.Tensor:
    """Map reference samples to data space by integrating from t = 0 to t = 1."""
    return integrate(field, z, 0.0, 1.0, steps)


def reference_log_density(z: torch.Tensor) -> torch.Tensor:
    """Log-density of N(0, REF_VARIANCE I) at each row of z."""
    dim = z.shape[1]
    return -0.5 * dim * math.log(2 * math.pi * REF_VARIANCE) - z.pow(2).sum(1) / (
        2 * REF_VARIANCE
    )


def _velocity_and_divergence(
    field: Field, x: torch.Tensor, t: torch.Tensor, probes: list[torch.Tensor] | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Velocity and divergence at (x, t); no probes means the exact trace."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        v = field(x, t)
        div = torch.zeros(x.shape[0], dtype=x.dtype)
        if probes is None:
            for i in range(x.shape[1]):
                (g,) = torch.autograd.grad(v[:, i].sum(), x, retain_graph=True)
                div = div + g[:, i]
        else:
            for e in probes:
                (g,) = torch.autograd.grad((v * e).sum(), x, retain_graph=True)
                div = div + (g * e).sum(dim=1) / len(probes)
    return v.detach(), div.detach()


def log_density(
    field: Field,
    x: torch.Tensor,
    steps: int,
    n_probes: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Model log-density at x; exact trace if n_probes is None, else Hutchinson."""
    probes = None
    if n_probes is not None:
        probes = [
            2.0 * torch.randint(0, 2, x.shape, generator=generator).to(x.dtype) - 1.0
            for _ in range(n_probes)
        ]
    h = -1.0 / steps
    t = 1.0
    acc = torch.zeros(x.shape[0], dtype=x.dtype)
    for _ in range(steps):
        k1, d1 = _velocity_and_divergence(field, x, _stage_time(t, x), probes)
        k2, d2 = _velocity_and_divergence(
            field, x + 0.5 * h * k1, _stage_time(t + 0.5 * h, x), probes
        )
        k3, d3 = _velocity_and_divergence(
            field, x + 0.5 * h * k2, _stage_time(t + 0.5 * h, x), probes
        )
        k4, d4 = _velocity_and_divergence(
            field, x + h * k3, _stage_time(t + h, x), probes
        )
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        acc = acc + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        t += h
    return reference_log_density(x) + acc

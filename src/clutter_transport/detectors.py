"""Detector statistics: latent energy of the learned map and the plug-in baselines."""

from __future__ import annotations

import numpy as np
import torch
from scipy import optimize, special

from .clutter import whiten
from .flow import Field, to_reference


def covariance_estimate(x: np.ndarray) -> np.ndarray:
    """Zero-mean sample covariance (1/n) sum x x^H of the rows of x."""
    return x.T @ x.conj() / len(x)


def estimate_texture_shape(energy: np.ndarray, d: int) -> float:
    """Texture shape from E log T = psi(d) + psi(nu) - log(nu), in [0.01, 1e4]."""
    target = float(np.mean(np.log(energy)) - special.digamma(d))

    def gap(nu: float) -> float:
        return float(special.digamma(nu) - np.log(nu) - target)

    lo, hi = 1e-2, 1e4
    if gap(hi) < 0:
        return hi
    if gap(lo) > 0:
        return lo
    return float(optimize.brentq(gap, lo, hi, xtol=1e-10))


@torch.no_grad()
def latent_energy(
    field: Field, x_real: np.ndarray, steps: int, chunk: int = 131072
) -> np.ndarray:
    """Squared norm of each row of x_real after mapping it to the reference space."""
    out = np.empty(len(x_real))
    for start in range(0, len(x_real), chunk):
        block = torch.from_numpy(np.ascontiguousarray(x_real[start : start + chunk]))
        z = to_reference(field, block, steps)
        out[start : start + chunk] = z.double().pow(2).sum(dim=1).numpy()
    return out


def matched_filter_statistics(
    x: np.ndarray, cov: np.ndarray, steering: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Whitened matched filter MF and normalised matched filter NMF of each row."""
    w_x = whiten(x, cov)
    w_p = whiten(steering[None, :], cov)[:, 0]
    mf = np.abs(w_p.conj() @ w_x) ** 2 / np.sum(np.abs(w_p) ** 2)
    return mf, mf / np.sum(np.abs(w_x) ** 2, axis=0)


def exceedance_counts(stat: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Number of entries of stat strictly above each threshold."""
    return np.sum(stat[:, None] > np.asarray(thresholds)[None, :], axis=0)


def partial_auc(null: np.ndarray, alt: np.ndarray, max_pfa: float) -> float:
    """Area under the ROC curve for false-alarm rates up to max_pfa, over max_pfa."""
    sorted_null = np.sort(null)
    pfa = 1.0 - np.searchsorted(sorted_null, alt, side="left") / len(null)
    return float(np.mean(np.clip(max_pfa - pfa, 0.0, None)) / max_pfa)


def ks_distance(values: np.ndarray, cdf):
    """Kolmogorov-Smirnov distance along the last axis between a sample and a cdf."""
    v = np.sort(values, axis=-1)
    n = v.shape[-1]
    f = cdf(v)
    rank = np.arange(1, n + 1)
    above = np.max(rank / n - f, axis=-1)
    below = np.max(f - (rank - 1) / n, axis=-1)
    return np.maximum(above, below)

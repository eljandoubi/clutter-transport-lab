"""Binomial intervals and a bootstrap interval for the experiment summaries."""

from __future__ import annotations

import numpy as np
from scipy import stats


def clopper_pearson(k, n, confidence: float = 0.95):
    """Exact two-sided Clopper-Pearson interval for k successes in n trials."""
    k = np.asarray(k, dtype=float)
    a = 1.0 - confidence
    lo = np.where(k > 0, stats.beta.ppf(a / 2, np.maximum(k, 1), n - k + 1), 0.0)
    hi = np.where(k < n, stats.beta.ppf(1 - a / 2, k + 1, np.maximum(n - k, 1)), 1.0)
    if lo.ndim == 0:
        return float(lo), float(hi)
    return lo, hi


def interval_covers(k, n, p: float, confidence: float = 0.95):
    """True where the Clopper-Pearson interval of k out of n contains p."""
    lo, hi = clopper_pearson(k, n, confidence)
    return (lo <= p) & (p <= hi)


def bootstrap_mean_ci(
    values, rng: np.random.Generator, n_boot: int = 2000, confidence: float = 0.95
):
    """Percentile bootstrap interval of the mean of a one-dimensional sample."""
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    a = 1.0 - confidence
    return float(np.quantile(means, a / 2)), float(np.quantile(means, 1 - a / 2))


def auroc(negative, positive) -> float:
    """Probability that a positive score exceeds a negative one, ties counting half."""
    ranks = stats.rankdata(np.concatenate([negative, positive]))
    n_pos, n_neg = len(positive), len(negative)
    return float((ranks[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

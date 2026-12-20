"""Binomial and Student-t intervals and the AUROC for the experiment summaries."""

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


def t_interval(values, confidence: float = 0.95):
    """Student-t interval of the mean of two or more values (exact if normal)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError("a t interval needs at least two values")
    half = stats.t.ppf(0.5 + confidence / 2, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return float(values.mean() - half), float(values.mean() + half)


def auroc(negative, positive) -> float:
    """Probability that a positive score exceeds a negative one, ties counting half."""
    ranks = stats.rankdata(np.concatenate([negative, positive]))
    n_pos, n_neg = len(positive), len(negative)
    return float((ranks[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

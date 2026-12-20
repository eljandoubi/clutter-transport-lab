"""Exact false-alarm laws of the known clutter models and of the plug-in detector."""

from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats

from .clutter import Clutter


def _log_compound_sf(d: int, nu: float, t) -> np.ndarray:
    """log P(tau G > t): tau ~ gamma(nu, scale 1/nu), G ~ gamma(d, 1), integer d."""
    t = np.asarray(t, dtype=float)
    flat = t.reshape(-1)
    positive = flat > 0
    safe = np.where(positive, flat, 1.0)
    k = np.arange(d)[:, None]
    z = (2.0 * np.sqrt(nu * safe))[None, :]
    log_t = np.log(safe)[None, :]
    log_terms = (
        np.log(2.0)
        + nu * np.log(nu)
        - special.gammaln(nu)
        + k * log_t
        - special.gammaln(k + 1)
        + 0.5 * (nu - k) * (log_t - np.log(nu))
        + np.log(special.kve(np.abs(nu - k), z))
        - z
    )
    log_sf = special.logsumexp(log_terms, axis=0)
    return np.where(positive, log_sf, 0.0).reshape(t.shape)


def _isf_from_log_sf(log_sf, alpha):
    """Solve log_sf(t) = log(alpha) by root finding in log t."""
    alpha = np.asarray(alpha, dtype=float)
    out = np.empty(alpha.shape)
    for idx, a in np.ndenumerate(alpha):
        out[idx] = np.exp(
            optimize.brentq(
                lambda u, a=a: float(log_sf(np.exp(u))) - np.log(a),
                np.log(1e-8),
                np.log(1e12),
                xtol=1e-13,
            )
        )
    return float(out) if out.ndim == 0 else out


def energy_sf(clutter: Clutter, t):
    """P(T > t) for the whitened energy T = x^H Sigma^-1 x."""
    if clutter.nu is None:
        return special.gammaincc(clutter.d, np.asarray(t, dtype=float))
    return np.exp(_log_compound_sf(clutter.d, clutter.nu, t))


def energy_isf(clutter: Clutter, alpha):
    """Threshold t with P(T > t) = alpha."""
    if clutter.nu is None:
        return special.gammainccinv(clutter.d, np.asarray(alpha, dtype=float))
    return _isf_from_log_sf(lambda t: _log_compound_sf(clutter.d, clutter.nu, t), alpha)


def matched_filter_sf(clutter: Clutter, eta):
    """P(MF > eta) for MF = |p^H Sigma^-1 x|^2 / (p^H Sigma^-1 p)."""
    if clutter.nu is None:
        return np.exp(-np.asarray(eta, dtype=float))
    return np.exp(_log_compound_sf(1, clutter.nu, eta))


def matched_filter_isf(clutter: Clutter, alpha):
    """Threshold eta with P(MF > eta) = alpha."""
    if clutter.nu is None:
        return -np.log(np.asarray(alpha, dtype=float))
    return _isf_from_log_sf(lambda t: _log_compound_sf(1, clutter.nu, t), alpha)


def nmf_sf(d: int, eta):
    """P(NMF > eta) = (1 - eta)^(d - 1), the same for every texture."""
    return (1.0 - np.asarray(eta, dtype=float)) ** (d - 1)


def nmf_isf(d: int, alpha):
    """Threshold eta with P(NMF > eta) = alpha."""
    return 1.0 - np.asarray(alpha, dtype=float) ** (1.0 / (d - 1))


def plugin_expected_pfa(n: int, d: int, threshold):
    """Mean false-alarm rate over training draws of the sample-covariance test."""
    return special.betainc(n - d + 1, d, n / (n + np.asarray(threshold, dtype=float)))


def energy_pd_gaussian(d: int, snr: float, eta):
    """Pd of the energy detector for a target of output SNR, Gaussian clutter."""
    return stats.ncx2.sf(2.0 * np.asarray(eta, dtype=float), 2 * d, 2.0 * snr)


def matched_filter_pd_gaussian(snr: float, eta):
    """Pd of the matched filter for a target of output SNR, Gaussian clutter."""
    return stats.ncx2.sf(2.0 * np.asarray(eta, dtype=float), 2, 2.0 * snr)


def true_log_density(clutter: Clutter, x: np.ndarray) -> np.ndarray:
    """Exact log-density of the clutter model at each row of x, per complex vector."""
    d = clutter.d
    energy = clutter.energy(x)
    base = -d * np.log(np.pi) - np.linalg.slogdet(clutter.covariance)[1]
    if clutter.nu is None:
        return base - energy
    nu = clutter.nu
    positive = energy > 0
    safe = np.where(positive, energy, 1.0)
    z = 2.0 * np.sqrt(nu * safe)
    log_f = (
        base
        + np.log(2.0)
        + nu * np.log(nu)
        - special.gammaln(nu)
        + 0.5 * (nu - d) * (np.log(safe) - np.log(nu))
        + np.log(special.kve(abs(nu - d), z))
        - z
    )
    # The density at the origin is finite only for nu > d.
    at_origin = np.inf
    if nu > d:
        at_origin = base + d * np.log(nu)
        at_origin += special.gammaln(nu - d) - special.gammaln(nu)
    return np.where(positive, log_f, at_origin)

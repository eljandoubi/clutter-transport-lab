"""Synthetic complex clutter: Gaussian and K-distributed (compound Gaussian) models."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


def toeplitz_covariance(d: int, rho: float) -> np.ndarray:
    """Real exponential-correlation covariance with entries rho**|i-j|."""
    idx = np.arange(d)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def steering_vector(d: int, doppler: float) -> np.ndarray:
    """Unit-norm complex steering vector exp(1j * doppler * k) / sqrt(d)."""
    return np.exp(1j * doppler * np.arange(d)) / np.sqrt(d)


def to_real(x: np.ndarray) -> np.ndarray:
    """Stack real and imaginary parts: complex (..., d) to float (..., 2d)."""
    return np.concatenate([x.real, x.imag], axis=-1)


def to_complex(r: np.ndarray) -> np.ndarray:
    """Inverse of to_real."""
    d = r.shape[-1] // 2
    return r[..., :d] + 1j * r[..., d:]


def whiten(x: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Return L^-1 x for each row of x (cov = L L^H), shape (d, n)."""
    chol = np.linalg.cholesky(cov)
    return solve_triangular(chol, x.T, lower=True)


def mahalanobis_energy(x: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Energy x^H cov^-1 x of each row of x."""
    return np.sum(np.abs(whiten(x, cov)) ** 2, axis=0)


@dataclass(frozen=True)
class Clutter:
    """Zero-mean complex clutter with Toeplitz covariance, Gaussian or textured."""

    d: int
    rho: float = 0.8
    nu: float | None = None  # texture shape with unit mean; None means Gaussian

    @property
    def name(self) -> str:
        if self.nu is None:
            return "gauss"
        return f"k{self.nu:g}".replace(".", "")

    @property
    def covariance(self) -> np.ndarray:
        return toeplitz_covariance(self.d, self.rho)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n vectors of shape (n, d); with a texture x = sqrt(tau) g."""
        chol = np.linalg.cholesky(self.covariance)
        g = rng.standard_normal((n, self.d)) + 1j * rng.standard_normal((n, self.d))
        x = (g / np.sqrt(2.0)) @ chol.T
        if self.nu is not None:
            tau = rng.gamma(self.nu, 1.0 / self.nu, size=n)
            x = x * np.sqrt(tau)[:, None]
        return x

    def energy(self, x: np.ndarray) -> np.ndarray:
        """Whitened energy x^H Sigma^-1 x of each row: the exact-model statistic."""
        return mahalanobis_energy(x, self.covariance)

    def chunks(self, n: int, seed: int, size: int = 100_000) -> Iterator[np.ndarray]:
        """First n vectors of the stream of a seed, in chunks of at most size."""
        for i, start in enumerate(range(0, n, size)):
            rng = np.random.default_rng([seed, i])
            # A full-size draw makes the stream the same whatever n is.
            yield self.sample(size, rng)[: n - start]


def inject_target(
    clutter: Clutter,
    x: np.ndarray,
    steering: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add a random-phase target of output SNR |a|^2 p^H Sigma^-1 p to each row."""
    w_p = whiten(steering[None, :], clutter.covariance)[:, 0]
    amplitude = np.sqrt(10.0 ** (snr_db / 10.0) / np.sum(np.abs(w_p) ** 2))
    phase = np.exp(2j * np.pi * rng.random(x.shape[0]))
    return x + amplitude * phase[:, None] * steering[None, :]

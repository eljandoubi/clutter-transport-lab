"""False-alarm counts of the learned, plug-in and oracle energy detectors."""

from __future__ import annotations

import numpy as np
from scipy import special

from .clutter import Clutter, mahalanobis_energy, to_real
from .detectors import (
    covariance_estimate,
    estimate_texture_shape,
    exceedance_counts,
    latent_energy,
)
from .flow import Field
from .references import energy_isf
from .runs import stream_seed

LEVELS = (1e-1, 1e-2, 1e-3, 1e-4)


def reference_thresholds(d: int, levels) -> np.ndarray:
    """Thresholds from the Gamma(d, 1) reference law: the guarantee under test."""
    return special.gammainccinv(d, np.asarray(levels, dtype=float))


def plugin_state(clutter: Clutter, train: np.ndarray, levels) -> dict:
    """Sample covariance and, for textured clutter, the compound-law thresholds."""
    cov_hat = covariance_estimate(train)
    state = {"cov": cov_hat}
    if clutter.nu is not None:
        nu_hat = estimate_texture_shape(mahalanobis_energy(train, cov_hat), clutter.d)
        compound = Clutter(clutter.d, clutter.rho, nu_hat)
        state["nu_hat"] = nu_hat
        state["thr_compound"] = energy_isf(compound, np.asarray(levels))
    return state


def evaluate_counts(
    clutter: Clutter,
    train: np.ndarray,
    nets: dict[int, Field],
    n_test: int,
    rk_steps: int,
    levels=LEVELS,
    stream: str = "test",
) -> dict:
    """Exceedance counts of every detector on a fixed hold-out stream of the model."""
    levels = np.asarray(levels, dtype=float)
    thr_oracle = energy_isf(clutter, levels)
    thr_ref = reference_thresholds(clutter.d, levels)
    state = plugin_state(clutter, train, levels)
    zeros = np.zeros(len(levels), dtype=np.int64)
    counts = {
        "oracle": zeros.copy(),
        "plugin_gauss": zeros.copy(),
        "learned": {step: zeros.copy() for step in nets},
    }
    if "thr_compound" in state:
        counts["plugin_compound"] = zeros.copy()
    for chunk in clutter.chunks(n_test, stream_seed(clutter, stream)):
        counts["oracle"] += exceedance_counts(clutter.energy(chunk), thr_oracle)
        plugin_energy = mahalanobis_energy(chunk, state["cov"])
        counts["plugin_gauss"] += exceedance_counts(plugin_energy, thr_ref)
        if "thr_compound" in state:
            counts["plugin_compound"] += exceedance_counts(
                plugin_energy, state["thr_compound"]
            )
        x_real = to_real(chunk).astype(np.float32)
        for step, net in nets.items():
            energy = latent_energy(net, x_real, rk_steps)
            counts["learned"][step] += exceedance_counts(energy, thr_ref)
    return {
        "levels": levels.tolist(),
        "n_test": n_test,
        "rk_steps": rk_steps,
        "nu_hat": state.get("nu_hat"),
        "oracle": counts["oracle"].tolist(),
        "plugin_gauss": counts["plugin_gauss"].tolist(),
        "plugin_compound": counts["plugin_compound"].tolist()
        if "plugin_compound" in counts
        else None,
        "learned": {str(s): c.tolist() for s, c in counts["learned"].items()},
    }

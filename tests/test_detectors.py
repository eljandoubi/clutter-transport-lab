import numpy as np
import torch
from scipy import stats as sps

from clutter_transport.clutter import Clutter
from clutter_transport.detectors import (
    covariance_estimate,
    estimate_texture_shape,
    exceedance_counts,
    ks_distance,
    latent_energy,
    matched_filter_statistics,
    partial_auc,
)


def test_covariance_estimate_hand_example():
    x = np.array([[1, 1j], [1, 0]])
    expected = np.array([[1, -0.5j], [0.5j, 0.5]])
    np.testing.assert_allclose(covariance_estimate(x), expected)


def test_texture_shape_estimate_recovers_the_true_shape():
    d = 8
    for nu in (0.5, 2.0):
        clutter = Clutter(d, nu=nu)
        energy = clutter.energy(clutter.sample(200_000, np.random.default_rng(20)))
        assert abs(estimate_texture_shape(energy, d) / nu - 1.0) < 0.05


def test_texture_shape_estimate_is_large_for_gaussian_clutter():
    clutter = Clutter(8)
    energy = clutter.energy(clutter.sample(200_000, np.random.default_rng(21)))
    assert estimate_texture_shape(energy, 8) > 50


def test_latent_energy_of_the_identity_flow_is_the_squared_norm():
    x = np.random.default_rng(22).normal(size=(7, 6)).astype(np.float32)
    got = latent_energy(lambda v, t: torch.zeros_like(v), x, 4)
    np.testing.assert_allclose(
        got, np.sum(x.astype(np.float64) ** 2, axis=1), rtol=1e-6
    )


def test_latent_energy_of_the_gaussian_scaling_flow():
    # data N(0, I/4) to reference N(0, I/2): the map is z = sqrt(2) x, so |z|^2 = 2|x|^2
    s1_sq, s0_sq = 0.25, 0.5

    def field(x, t):
        var_t = (1 - t) ** 2 * s0_sq + t**2 * s1_sq
        return (t * s1_sq - (1 - t) * s0_sq) / var_t * x

    x = np.random.default_rng(23).normal(0.0, 0.5, size=(50, 4)).astype(np.float32)
    got = latent_energy(field, x, 16)
    np.testing.assert_allclose(
        got, 2 * np.sum(x.astype(np.float64) ** 2, axis=1), rtol=1e-4
    )


def test_matched_filter_statistics_hand_example():
    x = np.array([[3 + 4j, 1j]])
    mf, nmf = matched_filter_statistics(x, np.eye(2), np.array([1.0, 0.0]))
    np.testing.assert_allclose(mf, [25.0])
    np.testing.assert_allclose(nmf, [25.0 / 26.0])


def test_matched_filter_statistics_match_the_direct_formula():
    clutter = Clutter(5, rho=0.6)
    x = clutter.sample(6, np.random.default_rng(24))
    p = np.exp(1j * 0.7 * np.arange(5)) / np.sqrt(5)
    sigma_inv = np.linalg.inv(clutter.covariance)
    num = np.abs(x @ sigma_inv @ p.conj()) ** 2
    mf_expected = num / np.real(p.conj() @ sigma_inv @ p)
    energy = np.real(np.einsum("ni,ij,nj->n", x.conj(), sigma_inv, x))
    mf, nmf = matched_filter_statistics(x, clutter.covariance, p)
    np.testing.assert_allclose(mf, mf_expected)
    np.testing.assert_allclose(nmf, mf_expected / energy)


def test_exceedance_counts_are_strict():
    counts = exceedance_counts(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 2.5, 4.0])
    )
    np.testing.assert_array_equal(counts, [4, 2, 0])


def test_partial_auc_of_separated_and_identical_scores():
    rng = np.random.default_rng(25)
    null = rng.normal(size=200_000)
    assert abs(partial_auc(null, null + 100.0, 0.01) - 1.0) < 1e-12
    same = partial_auc(null, rng.normal(size=200_000), 0.1)
    assert abs(same - 0.05) < 0.003


def test_ks_distance_of_a_point_mass_against_the_uniform_cdf():
    assert abs(ks_distance(np.full(10, 0.5), lambda v: np.clip(v, 0, 1)) - 0.5) < 1e-12


def test_ks_distance_matches_scipy_row_by_row():
    rows = np.random.default_rng(26).normal(size=(5, 40))
    got = ks_distance(rows, lambda v: sps.norm.cdf(v))
    for row, value in zip(rows, got, strict=True):
        assert abs(sps.ks_1samp(row, sps.norm.cdf).statistic - value) < 1e-12

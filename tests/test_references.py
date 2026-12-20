import numpy as np
import pytest
from scipy import integrate, special, stats

from clutter_transport.clutter import Clutter, inject_target, steering_vector
from clutter_transport.references import (
    energy_isf,
    energy_pd_gaussian,
    energy_sf,
    matched_filter_isf,
    matched_filter_pd_gaussian,
    matched_filter_sf,
    nmf_isf,
    nmf_sf,
    plugin_expected_pfa,
    true_log_density,
)
from clutter_transport.stats import clopper_pearson

MODELS = [Clutter(4), Clutter(4, nu=2.0), Clutter(4, nu=0.5)]


def mixture_by_quadrature(d, nu, t):
    """E_tau Q(d, t / tau) by adaptive quadrature over the gamma law of tau."""

    def integrand(tau):
        return special.gammaincc(d, t / tau) * stats.gamma.pdf(tau, nu, scale=1 / nu)

    value, _ = integrate.quad(integrand, 0, np.inf, epsabs=0, epsrel=1e-10, limit=500)
    return value


def mf_and_nmf(clutter, x, p):
    s_inv_x = np.linalg.solve(clutter.covariance, x.T).T
    s_inv_p = np.linalg.solve(clutter.covariance, p)
    num = np.abs(s_inv_x @ p.conj()) ** 2
    pp = np.real(p.conj() @ s_inv_p)
    xx = np.real(np.sum(x.conj() * s_inv_x, axis=1))
    return num / pp, num / (pp * xx)


def assert_rate_matches(count, n, p):
    lo, hi = clopper_pearson(count, n, confidence=0.999)
    assert lo <= p <= hi, f"{p} outside [{lo}, {hi}] for {count}/{n}"


def test_gaussian_energy_law_matches_hand_values():
    assert abs(energy_sf(Clutter(1), 2.0) - np.exp(-2.0)) < 1e-12
    assert abs(energy_sf(Clutter(2), 3.0) - np.exp(-3.0) * 4.0) < 1e-12


@pytest.mark.parametrize("clutter", MODELS, ids=lambda c: c.name)
def test_threshold_inverts_the_survival_function(clutter):
    alphas = np.array([1e-1, 1e-2, 1e-3, 1e-4])
    np.testing.assert_allclose(energy_sf(clutter, energy_isf(clutter, alphas)), alphas)
    assert abs(energy_sf(clutter, energy_isf(clutter, 1e-3)) - 1e-3) < 1e-12


@pytest.mark.parametrize("nu", [0.5, 2.0])
@pytest.mark.parametrize("d", [1, 4, 8])
def test_compound_energy_law_matches_quadrature(d, nu):
    for t in (0.5 * d, 2.0 * d, 6.0 * d):
        expected = mixture_by_quadrature(d, nu, t)
        np.testing.assert_allclose(energy_sf(Clutter(d, nu=nu), t), expected, rtol=1e-7)


@pytest.mark.parametrize("nu", [0.5, 2.0])
def test_one_dimensional_energy_law_is_the_k_distribution_tail(nu):
    t = np.array([0.3, 1.0, 4.0, 9.0])
    textbook = (
        2
        / special.gamma(nu)
        * (nu * t) ** (nu / 2)
        * special.kv(nu, 2 * np.sqrt(nu * t))
    )
    np.testing.assert_allclose(energy_sf(Clutter(1, nu=nu), t), textbook, rtol=1e-10)


@pytest.mark.parametrize("clutter", MODELS, ids=lambda c: c.name)
def test_energy_law_matches_monte_carlo(clutter):
    n = 300_000
    energy = clutter.energy(clutter.sample(n, np.random.default_rng(10)))
    for alpha in (1e-1, 1e-2):
        thr = energy_isf(clutter, alpha)
        assert_rate_matches(int(np.sum(energy > thr)), n, alpha)


@pytest.mark.parametrize("clutter", MODELS, ids=lambda c: c.name)
def test_matched_filter_and_nmf_laws_match_monte_carlo(clutter):
    n, d = 300_000, clutter.d
    p = steering_vector(d, 0.9)
    mf, nmf = mf_and_nmf(clutter, clutter.sample(n, np.random.default_rng(11)), p)
    for alpha in (1e-1, 1e-2):
        assert_rate_matches(
            int(np.sum(mf > matched_filter_isf(clutter, alpha))), n, alpha
        )
        assert_rate_matches(int(np.sum(nmf > nmf_isf(d, alpha))), n, alpha)


def test_nmf_law_matches_hand_values():
    assert abs(nmf_sf(2, 0.3) - 0.7) < 1e-12
    assert abs(nmf_sf(5, 0.5) - 0.5**4) < 1e-12


def test_matched_filter_law_is_the_one_dimensional_energy_law():
    assert abs(matched_filter_sf(Clutter(4), 1.5) - np.exp(-1.5)) < 1e-12
    clutter = Clutter(4, nu=2.0)
    eta = np.array([0.5, 2.0, 7.0])
    np.testing.assert_allclose(
        matched_filter_sf(clutter, eta), energy_sf(Clutter(1, nu=2.0), eta), rtol=1e-12
    )
    alphas = np.array([1e-1, 1e-3])
    np.testing.assert_allclose(
        matched_filter_sf(clutter, matched_filter_isf(clutter, alphas)), alphas
    )


def test_plugin_expected_rate_matches_simulation_and_exceeds_nominal():
    n, d, trials = 40, 4, 20_000
    clutter = Clutter(d)
    rng = np.random.default_rng(12)
    train = clutter.sample(trials * n, rng).reshape(trials, n, d)
    test = clutter.sample(trials, rng)
    cov_hat = np.einsum("tni,tnj->tij", train, train.conj()) / n
    energy = np.real(
        np.einsum(
            "ti,ti->t", test.conj(), np.linalg.solve(cov_hat, test[..., None])[..., 0]
        )
    )
    nominal = 0.1
    thr = special.gammainccinv(d, nominal)
    expected = float(plugin_expected_pfa(n, d, thr))
    count = int(np.sum(energy > thr))
    assert_rate_matches(count, trials, expected)
    assert expected > 1.2 * nominal
    assert clopper_pearson(count, trials, confidence=0.999)[0] > nominal


def test_plugin_expected_rate_tends_to_the_gamma_law_for_large_n():
    d, thr = 4, 9.0
    assert abs(plugin_expected_pfa(10**7, d, thr) - special.gammaincc(d, thr)) < 1e-5


def test_target_detection_laws_match_monte_carlo_in_gaussian_clutter():
    clutter = Clutter(4, rho=0.8)
    p = steering_vector(4, 1.2)
    n, snr_db = 200_000, 9.0
    rng = np.random.default_rng(13)
    x = inject_target(clutter, clutter.sample(n, rng), p, snr_db, rng)
    mf, _ = mf_and_nmf(clutter, x, p)
    energy = clutter.energy(x)
    snr = 10 ** (snr_db / 10)
    for alpha in (1e-1, 1e-2):
        thr_mf = matched_filter_isf(clutter, alpha)
        thr_e = energy_isf(clutter, alpha)
        assert_rate_matches(
            int(np.sum(mf > thr_mf)), n, float(matched_filter_pd_gaussian(snr, thr_mf))
        )
        assert_rate_matches(
            int(np.sum(energy > thr_e)), n, float(energy_pd_gaussian(4, snr, thr_e))
        )


def test_gaussian_log_density_hand_values():
    x = np.array([[0.0 + 0j], [1.0 + 1j]])
    expected = [-np.log(np.pi), -np.log(np.pi) - 2.0]
    np.testing.assert_allclose(true_log_density(Clutter(1), x), expected)


@pytest.mark.parametrize("nu", [0.5, 2.0])
def test_compound_log_density_matches_quadrature_over_the_texture(nu):
    clutter = Clutter(3, rho=0.5, nu=nu)
    x = clutter.sample(4, np.random.default_rng(40))
    logdet = np.linalg.slogdet(clutter.covariance)[1]

    def mixture(t):
        def integrand(tau):
            return tau**-3 * np.exp(-t / tau) * stats.gamma.pdf(tau, nu, scale=1 / nu)

        return integrate.quad(integrand, 0, np.inf, epsabs=0, epsrel=1e-10, limit=500)[
            0
        ]

    expected = [
        np.log(mixture(t)) - 3 * np.log(np.pi) - logdet for t in clutter.energy(x)
    ]
    np.testing.assert_allclose(true_log_density(clutter, x), expected, rtol=1e-8)


def test_compound_density_integrates_to_one_in_one_dimension():
    clutter = Clutter(1, nu=2.0)

    def radial(t):
        x = np.array([[np.sqrt(t) + 0j]])
        return np.pi * np.exp(true_log_density(clutter, x))[0]

    total, _ = integrate.quad(radial, 0, np.inf, epsabs=1e-10, limit=200)
    assert abs(total - 1.0) < 1e-6


@pytest.mark.parametrize("clutter", MODELS, ids=lambda c: c.name)
def test_energy_law_at_zero_is_one_without_warnings(clutter):
    with np.errstate(divide="raise", invalid="raise"):
        sf = energy_sf(clutter, np.array([0.0, 1.0]))
    assert sf[0] == 1.0 and 0.0 < sf[1] < 1.0


def test_compound_density_at_the_origin_is_the_limit_when_nu_exceeds_d():
    # E[1 / tau] = nu / (nu - 1) = 1.5 for nu = 3, so the density at 0 is 1.5 / pi
    clutter = Clutter(1, nu=3.0)
    origin = np.zeros((1, 1), dtype=complex)
    np.testing.assert_allclose(np.exp(true_log_density(clutter, origin)), 1.5 / np.pi)
    near = np.full((1, 1), 1e-5 + 0j)
    np.testing.assert_allclose(
        true_log_density(clutter, near), true_log_density(clutter, origin), atol=1e-3
    )


def test_compound_density_at_the_origin_diverges_when_nu_is_at_most_d():
    origin = np.zeros((1, 2), dtype=complex)
    assert true_log_density(Clutter(2, nu=0.5), origin)[0] == np.inf

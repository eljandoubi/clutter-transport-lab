import numpy as np

from clutter_transport.clutter import (
    Clutter,
    inject_target,
    steering_vector,
    to_complex,
    to_real,
    toeplitz_covariance,
)


def test_toeplitz_covariance_entries():
    cov = toeplitz_covariance(3, 0.5)
    expected = np.array([[1.0, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 1.0]])
    np.testing.assert_allclose(cov, expected)


def test_steering_vector_quarter_turn():
    p = steering_vector(4, np.pi / 2)
    np.testing.assert_allclose(p, np.array([1, 1j, -1, -1j]) / 2, atol=1e-12)


def test_real_embedding_round_trip_keeps_energy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 3)) + 1j * rng.standard_normal((5, 3))
    r = to_real(x)
    assert r.shape == (5, 6)
    np.testing.assert_allclose(to_complex(r), x)
    np.testing.assert_allclose(np.sum(r**2, axis=1), np.sum(np.abs(x) ** 2, axis=1))


def test_gaussian_clutter_has_the_requested_covariance_and_is_circular():
    clutter = Clutter(d=4, rho=0.8)
    x = clutter.sample(200_000, np.random.default_rng(1))
    sample_cov = x.T @ x.conj() / len(x)
    pseudo_cov = x.T @ x / len(x)
    np.testing.assert_allclose(sample_cov, clutter.covariance, atol=0.02)
    np.testing.assert_allclose(pseudo_cov, 0.0, atol=0.02)


def test_compound_clutter_has_unit_mean_texture_and_gamma_energy_moments():
    nu, d = 2.0, 4
    clutter = Clutter(d=d, rho=0.8, nu=nu)
    x = clutter.sample(400_000, np.random.default_rng(2))
    np.testing.assert_allclose(x.T @ x.conj() / len(x), clutter.covariance, atol=0.03)
    energy = clutter.energy(x)
    # E[T] = d and E[T^2] = (1 + 1/nu) d (d + 1) for T = tau * Gamma(d, 1)
    assert abs(energy.mean() - d) < 0.05
    assert abs(np.mean(energy**2) - (1 + 1 / nu) * d * (d + 1)) < 0.6


def test_name_encodes_the_texture_shape():
    assert Clutter(d=8).name == "gauss"
    assert Clutter(d=8, nu=2.0).name == "k2"
    assert Clutter(d=8, nu=0.5).name == "k05"


def test_stream_is_reproducible_and_has_the_requested_length():
    clutter = Clutter(d=3)
    a = np.concatenate(list(clutter.chunks(2500, seed=7, size=1000)))
    b = np.concatenate(list(clutter.chunks(2500, seed=7, size=1000)))
    c = np.concatenate(list(clutter.chunks(2500, seed=8, size=1000)))
    assert a.shape == (2500, 3)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_stream_prefix_is_shared_by_every_longer_stream():
    clutter = Clutter(d=3, nu=2.0)
    longest = np.concatenate(list(clutter.chunks(4100, seed=5, size=1000)))
    for n in (1, 999, 1000, 1300, 3000):
        short = np.concatenate(list(clutter.chunks(n, seed=5, size=1000)))
        np.testing.assert_array_equal(short, longest[:n])


def test_stream_never_reuses_a_draw_between_real_and_imaginary_parts():
    clutter = Clutter(d=1)
    short = np.concatenate(list(clutter.chunks(2500, seed=3, size=1000)))
    longer = np.concatenate(list(clutter.chunks(10_000, seed=3, size=1000)))
    assert np.intersect1d(short.imag, longer.real).size == 0
    assert np.intersect1d(short.real, longer.imag).size == 0
    n = len(longer)
    cross = np.mean(longer.real * longer.imag)
    assert abs(cross) < 5 * 0.5 / np.sqrt(n)
    assert abs(np.var(longer.real) - 0.5) < 5 * 0.5 * np.sqrt(2.0 / n)
    assert abs(np.var(longer.imag) - 0.5) < 5 * 0.5 * np.sqrt(2.0 / n)


def test_stream_chunks_are_distinct_draws():
    clutter = Clutter(d=1)
    stream = np.concatenate(list(clutter.chunks(3000, seed=4, size=1000)))
    assert stream.shape == (3000, 1)
    assert np.unique(stream).size == 3000


def test_injected_target_gives_the_requested_matched_filter_snr():
    d = 6
    clutter = Clutter(d=d, rho=0.7)
    p = steering_vector(d, 1.0)
    x = inject_target(
        clutter, np.zeros((5, d), dtype=complex), p, 10.0, np.random.default_rng(3)
    )
    sigma_inv_p = np.linalg.solve(clutter.covariance, p)
    mf = np.abs(x @ sigma_inv_p.conj()) ** 2 / np.real(p.conj() @ sigma_inv_p)
    np.testing.assert_allclose(mf, 10.0, rtol=1e-9)

import numpy as np
from scipy import stats as sps

from clutter_transport.stats import (
    auroc,
    bootstrap_mean_ci,
    clopper_pearson,
    interval_covers,
)


def test_zero_successes_upper_bound_is_closed_form():
    lo, hi = clopper_pearson(0, 100)
    assert lo == 0.0
    assert abs(hi - (1 - 0.025 ** (1 / 100))) < 1e-12


def test_all_successes_lower_bound_is_closed_form():
    lo, hi = clopper_pearson(50, 50)
    assert hi == 1.0
    assert abs(lo - 0.025 ** (1 / 50)) < 1e-12


def test_endpoints_solve_the_defining_binomial_equations():
    k, n = 3, 10
    lo, hi = clopper_pearson(k, n)
    assert abs(sps.binom.sf(k - 1, n, lo) - 0.025) < 1e-9
    assert abs(sps.binom.cdf(k, n, hi) - 0.025) < 1e-9


def test_vectorised_call_matches_scalar_calls():
    counts = np.array([0, 3, 10])
    lo, hi = clopper_pearson(counts, 10)
    for i, k in enumerate(counts):
        s_lo, s_hi = clopper_pearson(int(k), 10)
        assert abs(lo[i] - s_lo) < 1e-12 and abs(hi[i] - s_hi) < 1e-12


def test_interval_covers_the_true_rate_in_most_simulated_experiments():
    rng = np.random.default_rng(0)
    p, n, runs = 0.01, 5000, 2000
    k = rng.binomial(n, p, size=runs)
    coverage = interval_covers(k, n, p).mean()
    # exact intervals cover at least 95 percent in expectation; allow 4 errors
    assert coverage >= 0.95 - 4 * np.sqrt(0.95 * 0.05 / runs)
    assert coverage < 0.995


def test_bootstrap_interval_of_constant_sample_is_the_constant():
    lo, hi = bootstrap_mean_ci(np.full(20, 3.0), np.random.default_rng(1))
    assert lo == hi == 3.0


def test_bootstrap_interval_contains_the_mean_of_a_normal_sample():
    rng = np.random.default_rng(2)
    sample = rng.normal(5.0, 1.0, size=400)
    lo, hi = bootstrap_mean_ci(sample, rng)
    assert lo < 5.0 < hi
    assert hi - lo < 0.4


def test_auroc_counts_ordered_pairs_and_ties_as_half():
    assert auroc([1, 2], [3, 0]) == 0.5
    assert auroc([1, 2], [3, 4]) == 1.0
    assert auroc([1, 1], [1, 1]) == 0.5
    assert auroc([3, 4], [1, 2]) == 0.0

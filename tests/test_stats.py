import numpy as np
import pytest
from scipy import stats as sps

from clutter_transport.stats import (
    auroc,
    clopper_pearson,
    interval_covers,
    t_interval,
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


def test_t_interval_of_three_values_matches_the_hand_calculation():
    # mean 2, standard deviation 1, t quantile 4.303 on 2 degrees of freedom
    lo, hi = t_interval([1.0, 2.0, 3.0])
    half = 4.303 / np.sqrt(3.0)
    assert abs(lo - (2.0 - half)) < 1e-3 and abs(hi - (2.0 + half)) < 1e-3


def test_t_interval_of_a_constant_sample_is_the_constant():
    assert t_interval(np.full(4, 3.0)) == (3.0, 3.0)


def test_t_interval_needs_two_values():
    with pytest.raises(ValueError, match="two values"):
        t_interval([1.0])


def test_t_interval_has_its_stated_coverage_with_three_and_five_values():
    rng = np.random.default_rng(3)
    for n in (3, 5):
        draws = rng.standard_normal((4000, n))
        hits = [lo < 0.0 < hi for lo, hi in map(t_interval, draws)]
        assert abs(np.mean(hits) - 0.95) < 0.02


def test_auroc_counts_ordered_pairs_and_ties_as_half():
    assert auroc([1, 2], [3, 0]) == 0.5
    assert auroc([1, 2], [3, 4]) == 1.0
    assert auroc([1, 1], [1, 1]) == 0.5
    assert auroc([3, 4], [1, 2]) == 0.0

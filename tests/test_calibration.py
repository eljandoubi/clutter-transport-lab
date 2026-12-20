import numpy as np
import torch

from clutter_transport.calibration import (
    evaluate_counts,
    plugin_state,
    reference_thresholds,
)
from clutter_transport.clutter import Clutter
from clutter_transport.references import energy_isf
from clutter_transport.stats import clopper_pearson


def covers(count, n, p):
    lo, hi = clopper_pearson(count, n, confidence=0.999)
    return lo <= p <= hi


def test_reference_thresholds_hand_value():
    np.testing.assert_allclose(reference_thresholds(1, [0.1, 0.01]), np.log([10, 100]))


def test_plugin_state_has_texture_only_for_textured_clutter():
    gauss = Clutter(4)
    train = gauss.sample(1000, np.random.default_rng(30))
    assert "nu_hat" not in plugin_state(gauss, train, [0.1])
    textured = Clutter(4, nu=2.0)
    train = textured.sample(200_000, np.random.default_rng(31))
    state = plugin_state(textured, train, [0.1, 0.01])
    assert abs(state["nu_hat"] / 2.0 - 1.0) < 0.1
    exact = energy_isf(textured, np.array([0.1, 0.01]))
    np.testing.assert_allclose(state["thr_compound"], exact, rtol=0.08)


def test_identity_flow_on_white_clutter_has_the_nominal_false_alarm_rate():
    # for Sigma = I the data already follow the reference law: the zero field is exact
    clutter = Clutter(4, rho=0.0)
    train = clutter.sample(100_000, np.random.default_rng(32))
    n_test = 300_000
    levels = (1e-1, 1e-2, 1e-3)
    out = evaluate_counts(
        clutter, train, {1: lambda v, t: torch.zeros_like(v)}, n_test, 4, levels
    )
    for name in ("oracle", "plugin_gauss"):
        assert all(covers(c, n_test, a) for c, a in zip(out[name], levels, strict=True))
    learned = out["learned"]["1"]
    assert all(covers(c, n_test, a) for c, a in zip(learned, levels, strict=True))
    assert max(abs(a - b) for a, b in zip(learned, out["oracle"], strict=True)) <= 2


def test_counts_record_has_the_expected_fields():
    clutter = Clutter(3, nu=0.5)
    train = clutter.sample(2000, np.random.default_rng(33))
    out = evaluate_counts(
        clutter, train, {5: lambda v, t: torch.zeros_like(v)}, 1000, 2, (0.1, 0.01)
    )
    assert set(out) >= {
        "oracle",
        "plugin_gauss",
        "plugin_compound",
        "learned",
        "nu_hat",
    }
    assert out["levels"] == [0.1, 0.01] and out["n_test"] == 1000
    assert out["nu_hat"] > 0 and len(out["learned"]["5"]) == 2

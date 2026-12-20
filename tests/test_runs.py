import json

import numpy as np
import pytest

from clutter_transport.clutter import Clutter
from clutter_transport.flow import load_net
from clutter_transport.runs import (
    checkpoint_path,
    holdout,
    make_clutter,
    stream_seed,
    train_run,
    training_data,
)


def test_model_names_map_to_textures():
    assert make_clutter("gauss", 8).nu is None
    assert make_clutter("k2", 8).nu == 2.0
    assert make_clutter("k05", 8).nu == 0.5
    assert make_clutter("k05", 8).name == "k05"


def test_training_data_is_reproducible_and_depends_on_every_argument():
    c = make_clutter("k2", 4)
    a = training_data(c, 50, 0)
    np.testing.assert_array_equal(a, training_data(c, 50, 0))
    assert not np.allclose(a, training_data(c, 50, 1))
    assert not np.allclose(a[:40], training_data(c, 40, 0))
    assert not np.allclose(a, training_data(make_clutter("k05", 4), 50, 0))


def test_hold_out_streams_are_distinct_per_model_dimension_and_kind():
    seeds = {
        stream_seed(make_clutter(m, d), kind)
        for m in ("gauss", "k2", "k05")
        for d in (2, 4, 8, 16)
        for kind in ("test", "validation", "target", "scene", "calibration")
    }
    assert len(seeds) == 60


def test_calibration_stream_is_independent_of_the_test_stream():
    c = Clutter(2)
    test = holdout(c, 1000, "test")
    calibration = holdout(c, 1000, "calibration")
    assert np.intersect1d(test, calibration).size == 0


def test_hold_out_is_a_prefix_of_every_longer_stream():
    c = Clutter(2)
    short = holdout(c, 20_000, "test")
    longer = holdout(c, 150_000, "test")
    assert short.dtype == np.float32 and short.shape == (20_000, 4)
    np.testing.assert_array_equal(short, longer[:20_000])
    np.testing.assert_array_equal(holdout(c, 1000, "test"), longer[:1000])
    assert not np.allclose(short[:1000], holdout(c, 1000, "validation"))


def test_training_run_saves_every_checkpoint_and_is_resumable(tmp_path):
    c = make_clutter("gauss", 2)
    opts = {"hidden": 16, "layers": 2, "batch": 32}
    info = train_run(c, 200, 0, [10, 20], tmp_path, **opts)
    for step in (10, 20):
        net = load_net(checkpoint_path(tmp_path, c, 200, 0, step))
        assert net.dim == 4
    log_file = checkpoint_path(tmp_path, c, 200, 0, 20).with_suffix(".json")
    first = log_file.stat().st_mtime_ns
    again = train_run(c, 200, 0, [10, 20], tmp_path, **opts)
    assert log_file.stat().st_mtime_ns == first
    assert again == info == json.loads(log_file.read_text())
    assert info["options"]["hidden"] == 16 and info["steps"] == [10, 20]
    with pytest.raises(ValueError, match="trained with"):
        train_run(c, 200, 0, [10, 20], tmp_path, **(opts | {"hidden": 32}))

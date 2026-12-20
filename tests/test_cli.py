import argparse

import pytest

from clutter_transport.cli import earlier_records, write_json


def test_earlier_records_returns_the_records_and_refuses_other_options(tmp_path):
    path = tmp_path / "result.json"
    args = argparse.Namespace(rk_steps=8, seeds="0,1")
    assert earlier_records(path, args, ("rk_steps",)) == []
    options = {"rk_steps": 8, "seeds": "0"}
    write_json(path, {"meta": {"options": options}, "records": [{"seed": 0}]})
    assert earlier_records(path, args, ("rk_steps",)) == [{"seed": 0}]
    with pytest.raises(ValueError, match="rk_steps"):
        earlier_records(path, argparse.Namespace(rk_steps=16), ("rk_steps",))
    with pytest.raises(ValueError, match="n_test"):
        earlier_records(path, argparse.Namespace(n_test=5), ("n_test",))

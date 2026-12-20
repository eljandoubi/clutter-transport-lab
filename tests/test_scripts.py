import json

import pilot_validation
import train_flows


def test_train_flows_quick_writes_checkpoints_and_a_summary(tmp_path):
    runs = tmp_path / "runs"
    train_flows.main(["--quick", "--runs-dir", str(runs), "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "train_summary.json").read_text())
    assert len(summary["runs"]) == 6
    assert {r["model"] for r in summary["runs"]} == {"gauss", "k2", "k05"}
    assert len(list(runs.glob("*.pt"))) == 12
    assert summary["meta"]["options"]["quick"] is True


def test_pilot_quick_scores_every_checkpoint(tmp_path):
    args = ["--quick", "--runs-dir", str(tmp_path / "runs"), "--out", str(tmp_path)]
    pilot_validation.main(args)
    payload = json.loads((tmp_path / "pilot_validation.json").read_text())
    rows = payload["rows"]
    assert [r["step"] for r in rows] == [10, 20]
    assert all(r["val_fm_loss"] > 0 and len(r["ratio_by_level"]) == 3 for r in rows)

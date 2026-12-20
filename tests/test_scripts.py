import json

import e1_calibration
import e2_budget
import e3_power
import e4_shift
import e5_density
import e6_ablation
import pilot_validation
import pytest
import report
import train_flows


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    base = tmp_path_factory.mktemp("quick")
    return base / "runs", base / "results"


def quick(module, dirs, *extra):
    runs, out = dirs
    module.main(["--quick", "--runs-dir", str(runs), "--out", str(out), *extra])
    return out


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
    rows = json.loads((tmp_path / "pilot_validation.json").read_text())["rows"]
    assert [r["step"] for r in rows] == [10, 20]
    assert all(r["val_fm_loss"] > 0 and len(r["ratio_by_level"]) == 3 for r in rows)


def test_e1_quick_counts_every_detector_and_resumes(dirs):
    out = quick(e1_calibration, dirs)
    path = out / "e1_calibration.json"
    data = json.loads(path.read_text())
    records = data["records"]
    assert len(data["meta"]["plugin_expected_gauss"]["200"]) == 4
    assert len(records) == 6
    first = records[0]
    assert first["n_test"] == 2000 and len(first["oracle"]) == 4
    assert "20" in first["learned"] and first["plugin_compound"] is None
    assert records[2]["plugin_compound"] is not None
    integration = json.loads((out / "e1_integration.json").read_text())["rows"]
    assert len(integration) == 3
    assert set(integration[0]["by_steps"]) == {"2", "4", "8", "16", "32"}
    mtime = path.stat().st_mtime_ns
    quick(e1_calibration, dirs)
    assert path.stat().st_mtime_ns == mtime


def test_e2_quick_records_loss_and_counts_for_every_checkpoint(dirs):
    out = quick(e2_budget, dirs)
    data = json.loads((out / "e2_budget.json").read_text())
    assert len(data["records"]) == 6
    assert set(data["records"][0]["fm_loss"]) == {"10", "20"}
    assert set(data["records"][0]["learned"]) == {"10", "20"}
    assert data["meta"]["optimal_loss"]["gauss"] > 0


def test_e3_quick_has_every_detector_snr_and_a_gaussian_theory(dirs):
    out = quick(e3_power, dirs)
    records = json.loads((out / "e3_power.json").read_text())["records"]
    assert len(records) == 6
    by_model = {r["model"]: r for r in records}
    assert set(by_model["gauss"]["pd"]) == set(e3_power.DETECTORS)
    assert len(by_model["gauss"]["pd"]["learned_energy"]) == 2
    assert len(by_model["gauss"]["pd"]["learned_energy"][0]) == len(e3_power.SNR_DB)
    assert "theory" in by_model["gauss"] and "theory" not in by_model["k2"]


def test_e4_quick_scores_patches_and_scene_shifts(dirs):
    out = quick(e4_shift, dirs)
    records = json.loads((out / "e4_shift.json").read_text())["records"]
    assert len(records) == 6
    gauss = [r for r in records if r["model"] == "gauss"][0]
    assert set(gauss["patch"]) == {
        "target_8db",
        "target_12db",
        "target_16db",
        "power_x4",
    }
    assert set(gauss["scene"]) == {"rho_0.7", "rho_0.9", "texture_k2", "texture_k05"}
    assert "oracle_mf" in gauss["patch"]["target_8db"]
    assert "oracle_mf" not in gauss["patch"]["power_x4"]
    values = [v for by_det in gauss["scene"].values() for v in by_det.values()]
    assert all(0.0 <= v <= 1.0 for v in values)


def test_e5_quick_reports_density_error_and_counts(dirs):
    out = quick(e5_density, dirs)
    records = json.loads((out / "e5_density.json").read_text())["records"]
    assert len(records) == 4
    first = records[0]
    assert first["model"] == "gauss" and first["step"] == 20
    assert first["kl_se"] > 0 and first["true_nll"] > 0
    assert all(len(first[k]) == 3 for k in ("density", "latent", "oracle"))


def test_e6_quick_trains_every_variant_and_reuses_the_main_checkpoint(dirs):
    out = quick(e6_ablation, dirs)
    records = json.loads((out / "e6_ablation.json").read_text())["records"]
    assert [r["variant"] for r in records] == list(e6_ablation.VARIANTS)
    assert all(r["fm_loss"] > 0 and "20" in r["learned"] for r in records)


def test_report_prints_tables_and_writes_csv_and_figures(dirs, capsys):
    for module in (e1_calibration, e2_budget, e3_power, e4_shift, e5_density):
        quick(module, dirs)
    quick(e6_ablation, dirs)
    _, out = dirs
    report.main(["--results", str(out), "--step", "20", "--figures"])
    printed = capsys.readouterr().out
    titles = ("E1 measured", "E1 integration check", "E2 k2", "E3 k05", "E4 gauss")
    for title in titles + ("E5 density error", "E6 gauss"):
        assert title in printed
    assert "E2 checkpoint of the lowest validation loss" in printed
    tables = out / "tables"
    names = ("e1_calibration", "e2_budget", "e3_power", "e4_shift", "e5_density")
    for name in names + ("e6_ablation",):
        assert (tables / f"{name}.csv").stat().st_size > 0
    for name in ("e1_calibration", "e2_budget", "e2_loss_vs_error", "e3_power"):
        assert (out / f"fig_{name}.png").stat().st_size > 0

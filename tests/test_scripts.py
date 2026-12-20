import argparse
import csv
import json

import e1_calibration
import e2_budget
import e3_power
import e4_shift
import e5_density
import e5_rk_check
import e6_ablation
import numpy as np
import pilot_validation
import pytest
import report
import train_flows

from clutter_transport.clutter import Clutter
from clutter_transport.flow import VelocityNet
from clutter_transport.runs import RHO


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


def test_pilot_quick_scores_every_checkpoint(tmp_path, capsys):
    args = ["--quick", "--runs-dir", str(tmp_path / "runs"), "--out", str(tmp_path)]
    pilot_validation.main(args)
    rows = json.loads((tmp_path / "pilot_validation.json").read_text())["rows"]
    assert [r["step"] for r in rows] == [10, 20]
    assert all(r["val_fm_loss"] > 0 and len(r["ratio_by_level"]) == 3 for r in rows)
    report.main(["--results", str(tmp_path)])
    assert "Pilot at 20 steps" in capsys.readouterr().out
    assert (tmp_path / "tables" / "pilot_summary.csv").exists()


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


def test_e3_quick_has_every_detector_snr_doppler_and_a_gaussian_theory(dirs):
    out = quick(e3_power, dirs)
    records = json.loads((out / "e3_power.json").read_text())["records"]
    assert len(records) == 6
    by_model = {r["model"]: r for r in records}
    gauss = by_model["gauss"]
    assert set(gauss["by_doppler"]) == {"0", "1"}
    block = gauss["by_doppler"]["1"]
    assert block["doppler"] == 1.0
    assert set(block["pd"]) == set(e3_power.DETECTORS)
    assert len(block["pd"]["learned_energy"]) == 2
    assert len(block["pd"]["learned_energy"][0]) == len(e3_power.SNR_DB)
    assert gauss["n_cal"] == gauss["n_test"] == 2000
    assert set(block["false_alarms"]) == set(e3_power.DETECTORS)
    assert len(block["false_alarms"]["learned_energy"]) == len(e3_power.ALPHAS)
    assert "theory" in gauss and "theory" not in by_model["k2"]


def test_e3_thresholds_come_from_the_calibration_sample_and_counts_from_test():
    clutter = Clutter(4, RHO)
    rng = np.random.default_rng(0)
    cal, test = ({"x": clutter.sample(2000, rng)} for _ in range(2))
    for sample in (cal, test):
        sample["learned"] = np.sum(np.abs(sample["x"]) ** 2, axis=1)
    base = clutter.sample(50, rng)
    net = VelocityNet(8, hidden=16, layers=2)
    args = argparse.Namespace(rk_steps=1)
    out = e3_power.run_doppler(
        clutter, clutter.covariance, net, 0.0, cal, test, base, args
    )
    energy_cal, energy_test = clutter.energy(cal["x"]), clutter.energy(test["x"])
    expected, in_sample = [], []
    for alpha in e3_power.ALPHAS:
        expected.append(np.sum(energy_test > np.quantile(energy_cal, 1.0 - alpha)))
        in_sample.append(np.sum(energy_test > np.quantile(energy_test, 1.0 - alpha)))
    assert out["false_alarms"]["oracle_energy"] == expected
    assert expected != in_sample


def test_e3_draws_its_two_clutter_only_samples_from_calibration_and_test(monkeypatch):
    drawn = []
    real = e3_power.null_sample

    def spy(clutter, net, n, kind, args):
        drawn.append((kind, n))
        return real(clutter, net, n, kind, args)

    monkeypatch.setattr(e3_power, "null_sample", spy)
    clutter = Clutter(4, RHO)
    net = VelocityNet(8, hidden=16, layers=2)
    train = clutter.sample(100, np.random.default_rng(0))
    sizes = {"n_cal": 300, "n_test": 200, "n_target": 50, "rk_steps": 1}
    args = argparse.Namespace(dopplers="0", **sizes)
    out = e3_power.run_one(clutter, train, net, args)
    assert drawn == [("calibration", 300), ("test", 200)]
    assert set(out["by_doppler"]) == {"0"}


def test_e3_refuses_to_resume_a_file_written_with_other_options(dirs):
    path = quick(e3_power, dirs) / "e3_power.json"
    saved = path.read_text()
    data = json.loads(saved)
    data["meta"]["options"]["rk_steps"] = 8
    path.write_text(json.dumps(data))
    try:
        with pytest.raises(ValueError, match="rk_steps"):
            quick(e3_power, dirs)
    finally:
        path.write_text(saved)


def test_e4_quick_scores_patches_and_scene_shifts(dirs):
    out = quick(e4_shift, dirs)
    records = json.loads((out / "e4_shift.json").read_text())["records"]
    assert len(records) == 6
    gauss = [r for r in records if r["model"] == "gauss"][0]
    assert set(gauss["patch"]) == {
        "target_8db",
        "target_12db",
        "target_16db",
        "ridge_8db",
        "ridge_12db",
        "ridge_16db",
        "power_x4",
    }
    assert set(gauss["scene"]) == {"rho_0.7", "rho_0.9", "texture_k2", "texture_k05"}
    assert "oracle_mf" in gauss["patch"]["ridge_8db"]
    assert "oracle_mf" not in gauss["patch"]["power_x4"]
    scene = gauss["scene"]["rho_0.7"]
    assert set(scene) == {"oracle_energy", "plugin_gauss", "learned_energy"}
    k2 = [r for r in records if r["model"] == "k2"][0]
    assert set(k2["scene"]["rho_0.7"]) == set(scene) | {"plugin_compound"}
    values = [v for by_det in gauss["scene"].values() for v in by_det.values()]
    assert all(0.0 <= v <= 1.0 for v in values)
    assert set(gauss["nominal_ks"]) == set(scene)
    assert set(k2["nominal_ks"]) == set(k2["scene"]["rho_0.7"])
    assert all(0.0 < v < 1.0 for v in k2["nominal_ks"].values())


def test_e4_compound_plugin_equals_the_oracle_when_its_parameters_are_exact():
    clutter = Clutter(4, RHO, 2.0)
    net = VelocityNet(8, hidden=16, layers=2)
    args = argparse.Namespace(n_scenes=40, rk_steps=1)
    rng = np.random.default_rng(0)
    out, nominal = e4_shift.scene_auroc(
        clutter, clutter.covariance, 2.0, net, args, rng
    )
    assert set(out) == {"rho_0.7", "rho_0.9", "texture_gauss", "texture_k05"}
    for scores in out.values():
        assert scores["plugin_compound"] == pytest.approx(scores["oracle_energy"])
    assert nominal["plugin_compound"] == pytest.approx(nominal["oracle_energy"])
    assert any(
        s["plugin_gauss"] != pytest.approx(s["oracle_energy"]) for s in out.values()
    )


def test_e5_quick_reports_density_error_and_counts(dirs):
    out = quick(e5_density, dirs)
    records = json.loads((out / "e5_density.json").read_text())["records"]
    assert len(records) == 4
    first = records[0]
    assert first["model"] == "gauss" and first["step"] == 20
    assert first["kl_se"] > 0 and first["true_nll"] > 0
    assert all(len(first[k]) == 3 for k in ("density", "latent", "oracle"))


def test_e5_rk_check_quick_compares_each_step_count_with_the_finest(dirs):
    out = quick(e5_rk_check, dirs)
    records = json.loads((out / "e5_rk_check.json").read_text())["records"]
    assert len(records) == 4
    by_steps = records[0]["by_steps"]
    assert set(by_steps) == {"2", "4"}
    assert by_steps["4"]["kl_minus_finest"] == 0.0
    assert by_steps["4"]["max_abs_diff"] == 0.0
    assert by_steps["2"]["max_abs_diff"] > 0.0


def test_e6_quick_trains_every_variant_and_reuses_the_main_checkpoint(dirs):
    out = quick(e6_ablation, dirs)
    records = json.loads((out / "e6_ablation.json").read_text())["records"]
    assert [r["variant"] for r in records] == list(e6_ablation.VARIANTS)
    assert all(r["fm_loss"] > 0 and "20" in r["learned"] for r in records)


def test_report_prints_tables_and_writes_csv_and_figures(dirs, capsys):
    for module in (e1_calibration, e2_budget, e3_power, e4_shift, e5_density):
        quick(module, dirs)
    quick(e5_rk_check, dirs)
    quick(e6_ablation, dirs)
    _, out = dirs
    report.main(["--results", str(out), "--step", "20", "--figures"])
    printed = capsys.readouterr().out
    titles = ("E1 measured", "E1 integration check", "E2 k2", "E3 k05", "E4 gauss")
    for title in titles + ("E5 density error", "E6 gauss"):
        assert title in printed
    assert "scene: nominal KS" in printed
    assert "E5 log-density against the RK4 step count" in printed
    assert "E2 checkpoint of the lowest validation loss" in printed
    assert "E1 learned minus plug-in" in printed
    assert "E3 oracle Pd against the closed form" in printed
    assert "E3 realised over nominal false-alarm rate on the test stream" in printed
    tables = out / "tables"
    names = ("e1_calibration", "e2_budget", "e3_power", "e4_shift", "e5_density")
    for name in names + ("e6_ablation", "e3_false_alarm"):
        assert (tables / f"{name}.csv").stat().st_size > 0
    assert (tables / "e4_nominal_ks.csv").stat().st_size > 0
    with (tables / "e2_selected.csv").open() as f:
        selected = list(csv.DictReader(f))
    assert {"level", "ratio_mean", "covered", "selected_steps"} <= set(selected[0])
    assert all(float(r["ratio_mean"]) >= 0 for r in selected)
    for name in ("e1_calibration", "e2_budget", "e2_loss_vs_error", "e3_power"):
        assert (out / f"fig_{name}.png").stat().st_size > 0


def test_report_formats_ratios_with_three_significant_digits():
    assert report.sig(6753.9) == "6754"
    assert report.sig(77.12) == "77.1"
    assert report.sig(1.157) == "1.16"


def test_report_span_collapses_equal_ends():
    assert report.span(1.001, 1.003) == "1.00"
    assert report.span(0.96, 1.04) == "0.96 to 1.04"
    assert report.span(0.1234, 0.5678, 3) == "0.123 to 0.568"


def test_report_orders_e4_cases_by_kind_and_snr():
    cases = [
        ("scene", "rho_0.7"),
        ("patch", "ridge_8db"),
        ("patch", "target_16db"),
        ("patch", "power_x4"),
        ("patch", "target_8db"),
        ("patch", "target_12db"),
    ]
    ordered = sorted(cases, key=report.case_order)
    assert [name for _, name in ordered] == [
        "target_8db",
        "target_12db",
        "target_16db",
        "ridge_8db",
        "power_x4",
        "rho_0.7",
    ]

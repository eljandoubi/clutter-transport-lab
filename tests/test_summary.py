import math

from clutter_transport.summary import (
    ablation_rows,
    budget_rows,
    calibration_rows,
    density_rows,
    false_alarm_rows,
    log_ratio,
    loss_error_correlation,
    nominal_ks_rows,
    paired_rows,
    pilot_rows,
    power_gap_rows,
    power_rows,
    selected_rows,
    shift_rows,
    theory_gaps,
)


def e1_record(seed, oracle, learned):
    return {
        "model": "gauss",
        "n_train": 1000,
        "seed": seed,
        "levels": [0.1, 0.01],
        "n_test": 1000,
        "oracle": oracle,
        "plugin_gauss": oracle,
        "plugin_compound": None,
        "learned": {"16000": learned},
    }


def test_log_ratio_is_zero_when_the_half_count_rate_equals_nominal():
    assert abs(log_ratio(9.5, 1000, 0.01)) < 1e-12
    assert abs(log_ratio(99.5, 1000, 0.1) - 0.0) < 1e-12
    assert abs(log_ratio(99.5, 1000, 0.01) - 1.0) < 1e-12


def test_calibration_rows_hand_values():
    records = [
        e1_record(0, [100, 10], [110, 20]),
        e1_record(1, [90, 12], [100, 20]),
    ]
    rows = calibration_rows(records, ["oracle", "learned"], 16000)
    by_key = {(r["detector"], r["level"]): r for r in rows}
    oracle = by_key[("oracle", 0.1)]
    assert math.isclose(oracle["ratio_mean"], 0.95)
    assert math.isclose(oracle["ratio_min"], 0.9) and math.isclose(
        oracle["ratio_max"], 1.0
    )
    assert oracle["covered"] == 2 and oracle["n_seeds"] == 2
    # 20 of 1000 has a 95 percent interval of about [0.012, 0.031]: it excludes 0.01
    assert by_key[("learned", 0.01)]["covered"] == 0
    assert math.isclose(by_key[("learned", 0.01)]["ratio_mean"], 2.0)


def e2_record(seed, n_train, losses, counts):
    return {
        "model": "gauss",
        "n_train": n_train,
        "seed": seed,
        "levels": [0.1, 0.01, 0.001],
        "n_test": 1000,
        "learned": {str(s): c for s, c in counts.items()},
        "fm_loss": {str(s): v for s, v in losses.items()},
    }


def test_budget_rows_average_the_loss_and_subtract_the_optimum():
    counts = {10: [99, 9, 0], 20: [99, 9, 0]}
    records = [
        e2_record(0, 1000, {10: 3.0, 20: 2.5}, counts),
        e2_record(1, 1000, {10: 3.2, 20: 2.7}, counts),
    ]
    rows = budget_rows(records, {"gauss": 2.0})
    assert [r["step"] for r in rows] == [10, 20]
    assert math.isclose(rows[0]["fm_loss"], 3.1) and math.isclose(
        rows[0]["excess_loss"], 1.1
    )
    assert math.isclose(rows[1]["excess_loss"], 0.6)
    expected = [math.log10(0.995), math.log10(0.95), math.log10(0.5)]
    assert all(
        math.isclose(a, b)
        for a, b in zip(rows[0]["log10_ratio"], expected, strict=True)
    )


def test_loss_error_correlation_sign():
    records = []
    for i, (loss, c) in enumerate([(1.0, 10), (2.0, 30), (3.0, 90), (4.0, 300)]):
        counts = {1: [c, c, c]}
        records.append(e2_record(i, 1000, {1: loss}, counts))
    out = loss_error_correlation(records, "gauss")
    assert out["n_points"] == 4 and math.isclose(out["spearman_all"], 1.0)
    assert out["levels_used"] == [0.1, 0.01, 0.001]
    assert math.isclose(out["spearman_by_n_train"][1000], 1.0)
    for r, loss in zip(records, [4.0, 3.0, 2.0, 1.0], strict=True):
        r["fm_loss"]["1"] = loss
    assert math.isclose(loss_error_correlation(records, "gauss")["spearman_all"], -1.0)


def power_record(seed, by_doppler, model="k2"):
    def block(doppler, pd, pauc):
        pd = {name: [values] for name, values in pd.items()}
        return {"doppler": doppler, "pd": pd, "pauc": pauc}

    return {
        "model": model,
        "n_train": 100,
        "seed": seed,
        "alphas": [0.01],
        "snr_db": [0, 10],
        "by_doppler": {str(d): block(d, *args) for d, args in by_doppler.items()},
    }


def test_power_rows_summarise_over_seeds_and_dopplers():
    records = [
        power_record(
            0,
            {
                0.0: ({"learned_energy": [0.1, 0.5]}, {"learned_energy": [0.2, 0.6]}),
                1.0: ({"learned_energy": [0.2, 0.4]}, {"learned_energy": [0.3, 0.5]}),
            },
        ),
        power_record(
            1,
            {
                0.0: ({"learned_energy": [0.3, 0.7]}, {"learned_energy": [0.4, 0.8]}),
                1.0: ({"learned_energy": [0.2, 0.6]}, {"learned_energy": [0.3, 0.7]}),
            },
        ),
    ]
    rows = power_rows(records)
    assert {r["doppler"] for r in rows} == {0.0, 1.0}
    top = [r for r in rows if r["snr_db"] == 10 and r["doppler"] == 0.0][0]
    assert (
        math.isclose(top["pd_mean"], 0.6)
        and top["pd_min"] == 0.5
        and top["pd_max"] == 0.7
    )
    assert math.isclose(top["pauc_mean"], 0.7)
    other = [r for r in rows if r["snr_db"] == 10 and r["doppler"] == 1.0][0]
    assert math.isclose(other["pd_mean"], 0.5)


def test_power_gap_rows_subtract_the_reference_seed_by_seed():
    records = [
        power_record(
            seed,
            {
                0.5: (
                    {"learned_energy": [0.2, learned], "oracle_energy": [0.2, 0.4]},
                    {},
                )
            },
        )
        for seed, learned in ((0, 0.5), (1, 0.7))
    ]
    rows = {r["snr_db"]: r for r in power_gap_rows(records)}
    flat, top = rows[0], rows[10]
    assert flat["gap_mean"] == 0.0 and flat["ci_low"] == flat["ci_high"] == 0.0
    # gaps 0.1 and 0.3: mean 0.2, half width 12.706 * 0.2 / 2 on one degree of freedom
    half = 12.706 * 0.2 / 2.0
    assert math.isclose(top["gap_mean"], 0.2)
    assert math.isclose(top["gap_min"], 0.1) and math.isclose(top["gap_max"], 0.3)
    assert math.isclose(top["ci_low"], 0.2 - half, abs_tol=1e-3)
    assert math.isclose(top["ci_high"], 0.2 + half, abs_tol=1e-3)
    assert top["doppler"] == 0.5 and top["n_seeds"] == 2


def test_false_alarm_rows_divide_counts_by_the_test_size_and_the_nominal_rate():
    def record(seed, counts):
        block = {"doppler": 0.0, "false_alarms": {"learned_energy": counts}}
        return {
            "model": "k2",
            "n_train": 100,
            "seed": seed,
            "alphas": [0.01, 0.001],
            "n_test": 1000,
            "by_doppler": {"0": block},
        }

    rows = {
        r["alpha"]: r
        for r in false_alarm_rows([record(0, [10, 1]), record(1, [14, 3])])
    }
    assert math.isclose(rows[0.01]["ratio_mean"], 1.2)
    assert math.isclose(rows[0.01]["ratio_min"], 1.0)
    assert math.isclose(rows[0.01]["ratio_max"], 1.4)
    assert math.isclose(rows[0.001]["ratio_mean"], 2.0)
    assert rows[0.001]["n_values"] == 2 and rows[0.001]["detector"] == "learned_energy"


def test_shift_rows_summarise_over_seeds():
    shifts = [
        {
            "model": "k2",
            "n_train": 100,
            "patch": {"a": {"x": 0.6}},
            "scene": {"b": {"x": 0.9}},
        },
        {
            "model": "k2",
            "n_train": 100,
            "patch": {"a": {"x": 0.8}},
            "scene": {"b": {"x": 0.7}},
        },
    ]
    got = {(r["kind"], r["case"]): r for r in shift_rows(shifts)}
    assert math.isclose(got[("patch", "a")]["auroc_mean"], 0.7)
    assert (
        got[("scene", "b")]["auroc_min"] == 0.7
        and got[("scene", "b")]["auroc_max"] == 0.9
    )


def test_nominal_ks_rows_average_the_scene_distance_over_seeds():
    records = [
        {"model": "k2", "n_train": 100, "nominal_ks": {"learned_energy": v}}
        for v in (0.10, 0.14)
    ]
    records.append({"model": "k2", "n_train": 100})
    (row,) = nominal_ks_rows(records)
    assert row["detector"] == "learned_energy" and row["n_seeds"] == 2
    assert math.isclose(row["ks_mean"], 0.12)
    assert row["ks_min"] == 0.10 and row["ks_max"] == 0.14


def test_density_rows_group_by_model_and_size():
    base = {
        "model": "gauss",
        "n_train": 100,
        "step": 20,
        "levels": [0.1],
        "n_test": 1000,
    }
    records = [
        base
        | {"seed": 0, "kl_estimate": 0.2, "kl_se": 0.01}
        | {"oracle": [100], "latent": [120], "density": [90]},
        base
        | {"seed": 1, "kl_estimate": 0.4, "kl_se": 0.03}
        | {"oracle": [100], "latent": [110], "density": [100]},
    ]
    kl, cal = density_rows(records, 20)
    assert kl[0]["n_seeds"] == 2 and math.isclose(kl[0]["kl_mean"], 0.3)
    assert math.isclose(kl[0]["kl_se_mean"], 0.02)
    by_detector = {r["detector"]: r for r in cal}
    assert math.isclose(by_detector["latent"]["ratio_mean"], 1.15)
    assert math.isclose(by_detector["density"]["ratio_mean"], 0.95)


def test_ablation_rows_follow_the_variant_order_and_average_seeds():
    base = {"model": "gauss", "step": 5, "levels": [0.1, 0.01], "n_test": 1000}
    records = [
        base
        | {"variant": "wide", "seed": 0, "learned": {"5": [100, 10]}}
        | {"fm_loss": 1.0},
        base
        | {"variant": "wide", "seed": 1, "learned": {"5": [130, 30]}}
        | {"fm_loss": 2.0},
        base
        | {"variant": "main", "seed": 0, "learned": {"5": [100, 10]}}
        | {"fm_loss": 3.0},
    ]
    rows = ablation_rows(records, ["main", "wide"])
    assert [r["variant"] for r in rows] == ["main", "wide"]
    wide = rows[1]
    assert wide["n_seeds"] == 2 and math.isclose(wide["fm_loss"], 1.5)
    assert math.isclose(wide["ratio_mean"][0], 1.15)
    assert math.isclose(wide["ratio_mean"][1], 2.0)
    assert wide["ratio_min"][1] == 1.0 and math.isclose(wide["ratio_max"][1], 3.0)
    # 130 and 30 of 1000 exclude 0.1 and 0.01, the other seed covers both
    assert wide["covered"] == [1, 1]


def test_selected_rows_take_the_checkpoint_of_lowest_loss_in_each_run():
    base = {"model": "gauss", "n_train": 100, "levels": [0.1, 0.01], "n_test": 1000}
    records = [
        base
        | {"seed": 0, "learned": {"5": [100, 10], "9": [300, 90]}}
        | {"fm_loss": {"5": 1.0, "9": 2.0}},
        base
        | {"seed": 1, "learned": {"5": [300, 90], "9": [110, 12]}}
        | {"fm_loss": {"5": 2.0, "9": 1.0}},
    ]
    (row,) = selected_rows(records)
    assert row["selected_steps"] == [5, 9]
    assert math.isclose(row["ratio_mean"][0], 1.05)
    assert math.isclose(row["ratio_mean"][1], 1.1)
    assert row["covered"] == [2, 2]


def test_paired_rows_subtract_the_plug_in_log_ratio_seed_by_seed():
    base = {"model": "gauss", "n_train": 100, "levels": [0.1], "n_test": 1000}
    records = [
        base | {"seed": 0, "learned": {"5": [200]}, "plugin_gauss": [100]},
        base | {"seed": 1, "learned": {"5": [400]}, "plugin_gauss": [100]},
    ]
    (row,) = paired_rows(records, 5)
    low = math.log10(2.005 / 1.005)
    high = math.log10(4.005 / 1.005)
    # two seeds: the half width is 12.706 * (high - low) / 2 on one degree of freedom
    half = 12.706 * (high - low) / 2.0
    assert row["baseline"] == "plugin_gauss" and row["n_seeds"] == 2
    assert math.isclose(row["diff_mean"], (low + high) / 2)
    assert math.isclose(row["ci_low"], row["diff_mean"] - half, abs_tol=1e-3)
    assert math.isclose(row["ci_high"], row["diff_mean"] + half, abs_tol=1e-3)


def test_pilot_rows_average_the_last_step_over_models_and_sizes():
    rows = [
        {"lr": 0.001, "hidden": 128, "step": 2, "mean_abs_log10_ratio": 0.9},
        {"lr": 0.001, "hidden": 128, "step": 8, "mean_abs_log10_ratio": 0.2},
        {"lr": 0.001, "hidden": 128, "step": 8, "mean_abs_log10_ratio": 0.4},
        {"lr": 0.002, "hidden": 128, "step": 8, "mean_abs_log10_ratio": 0.1},
    ]
    first, second = pilot_rows(rows, 8)
    assert (first["lr"], first["cells"]) == (0.001, 2)
    assert math.isclose(first["error"], 0.3)
    assert (second["lr"], second["cells"], second["error"]) == (0.002, 1, 0.1)


def test_theory_gaps_keep_the_largest_gap_over_snr_doppler_and_records():
    def block(doppler, pd):
        return {"doppler": doppler, "pd": {"oracle_mf": pd}, "pauc": {}}

    record = {
        "alphas": [0.01, 0.001],
        "theory": {"oracle_mf": [[0.49, 0.92], [0.40, 0.75]]},
        "by_doppler": {
            "0": block(0.0, [[0.50, 0.90], [0.40, 0.80]]),
            "1": block(1.0, [[0.45, 0.85], [0.40, 0.70]]),
        },
    }
    other = {"alphas": [0.01, 0.001], "by_doppler": {}}
    first, second = theory_gaps([record, other])
    assert (first["detector"], first["alpha"]) == ("oracle_mf", 0.001)
    assert math.isclose(first["max_abs_gap"], 0.05)
    assert math.isclose(second["max_abs_gap"], 0.07)

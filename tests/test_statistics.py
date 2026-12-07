import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from analysis.statistics import (BOOTSTRAP_RESAMPLES, contrast, hodges_lehmann, holm, interaction_test, leland_slope, paired_t_test, ratio_minus_one, run_tests, sensitivity, signed_rank_test, summary_table, verdict, world_bootstrap)


def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9, 0.7]) == pytest.approx([1.0, 1.0, 1.0])


def test_paired_t_finds_a_planted_difference():
    rng = np.random.default_rng(0)
    control = rng.normal(0.0, 0.05, 200)
    treatment = control + rng.normal(0.03, 0.01, 200)

    result = paired_t_test(treatment, control)

    assert result["p_value"] < 1e-10
    assert result["ci_low"] < 0.03 < result["ci_high"]
    assert result["bootstrap_low"] < 0.03 < result["bootstrap_high"]
    assert result["n"] == 200 and result["standardised"] > 2


def test_positive_share_counts_the_worlds_above_zero():
    result = paired_t_test([0.03, 0.01, -0.02, 0.05], [0.0, 0.0, 0.0, 0.0])
    assert result["positive_share"] == 0.75


def test_signed_rank_direction():
    rng = np.random.default_rng(1)
    control = rng.normal(0.0, 0.05, 200)
    treatment = control + rng.normal(-0.02, 0.01, 200)

    result = signed_rank_test(treatment, control)

    assert result["p_value"] < 1e-10
    assert result["ci_low"] < result["hodges_lehmann"] < result["ci_high"] < 0
    assert result["negative_share"] > 0.9


def test_interaction_equals_the_fixed_effects_regression():
    rng = np.random.default_rng(2)
    n = 50
    world = rng.normal(0, 0.05, n)
    single_off = world + rng.normal(0, 0.01, n)
    single_on = single_off + 0.04 + rng.normal(0, 0.01, n)


    daily_off = world + rng.normal(0, 0.01, n)
    daily_on = daily_off + 0.015 + rng.normal(0, 0.01, n)

    result = interaction_test(single_on, single_off, daily_on, daily_off)

    gap = np.concatenate([single_off, single_on, daily_off, daily_on])
    impact = np.repeat([0.0, 1.0, 0.0, 1.0], n)
    single = np.repeat([1.0, 1.0, 0.0, 0.0], n)


    design = np.column_stack([impact, single, impact * single, np.tile(np.eye(n), (4, 1))])
    beta = np.linalg.lstsq(design, gap, rcond=None)[0][2]

    assert result["beta"] == pytest.approx(beta, abs=1e-10)
    assert result["p_value"] < 1e-6 and result["ci_low"] < 0.025 < result["ci_high"]
    assert 0.2 < result["ratio"] < 0.6


def test_interaction_checks_the_double_differences():
    rng = np.random.default_rng(6)
    single_on, single_off, daily_on, daily_off = rng.normal(0.0, 0.01, (4, 60))
    double = (single_on - single_off) - (daily_on - daily_off)

    result = interaction_test(single_on, single_off, daily_on, daily_off)

    assert result["degrees_of_freedom"] == 59
    assert result["shapiro_p"] == pytest.approx(stats.shapiro(double).pvalue)
    assert (result["bootstrap_low"], result["bootstrap_high"]) == pytest.approx(world_bootstrap(np.mean, double))
    assert result["bootstrap_low"] < result["beta"] < result["bootstrap_high"]


def test_leland_slope_recovers_a_planted_pass_through():
    rng = np.random.default_rng(3)

    leland = np.tile([0.0, 0.013, 0.065, 0.13, 0.26], (100, 1))
    gaps = 0.01 + 0.9 * leland + rng.normal(0, 0.002, leland.shape)

    result = leland_slope(gaps, leland)
    assert result["ci_low"] < 0.9 < result["ci_high"] < 1.0


def test_world_bootstrap_covers_the_mean():
    sample = np.random.default_rng(4).normal(0.02, 0.01, 300)
    low, high = world_bootstrap(np.mean, sample)


    assert low < 0.02 < high and high - low < 0.01


def test_world_bootstrap_draws_the_named_number_of_resamples():
    drawn = []

    def recording_mean(sample):
        drawn.append(len(sample))
        return sample.mean()

    world_bootstrap(recording_mean, np.arange(5.0))
    assert drawn == [5] * BOOTSTRAP_RESAMPLES and BOOTSTRAP_RESAMPLES == 10_000


def test_verdict_places_the_interval_against_the_band():
    assert verdict(0.006, 0.02) == "above" and verdict(-0.02, -0.006) == "below"
    assert verdict(-0.004, 0.004) == "negligible"
    assert verdict(0.004, 0.02) == verdict(-0.02, 0.004) == verdict(-0.01, 0.01) == "inconclusive"


def test_hodges_lehmann_is_the_median_of_the_walsh_averages():
    result = signed_rank_test([1.0, 2.0, 6.0], [0.0, 0.0, 0.0])
    assert result["hodges_lehmann"] == pytest.approx(np.median([1.0, 1.5, 3.5, 2.0, 4.0, 6.0]))


def test_contrast_gives_the_t_interval_of_the_mean_difference():
    result = contrast([1.0, 2.0, 4.0], [0.0, 0.0, 0.0])
    margin = 4.302653 * np.std([1.0, 2.0, 4.0], ddof=1) / np.sqrt(3)
    assert (result["mean"], result["n"]) == (pytest.approx(7 / 3), 3)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((7 / 3 - margin, 7 / 3 + margin), rel=1e-6)


def test_ratio_minus_one_gives_the_t_interval_of_the_mean_excess():
    result = ratio_minus_one(pd.Series([1.1, 1.3]))
    margin = 12.706205 * 0.1
    assert (result["mean"], result["n"]) == (pytest.approx(0.2), 2)
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((0.2 - margin, 0.2 + margin), rel=1e-6)


def test_sensitivity_pairs_the_levels_and_flags_the_intervals_above_zero():
    table = pd.DataFrame({"large_on": [0.03, 0.04, 0.05], "large_off": [0.0, 0.0, 0.0],
                          "small_on": [0.01, -0.02, 0.02], "small_off": [0.0, 0.0, 0.0]})
    rows = sensitivity(table, ["large_on", "small_on"], ["large_off", "small_off"], [2, 1])

    assert [row["level"] for row in rows] == [2, 1]
    assert [row["mean"] for row in rows] == pytest.approx([0.04, 0.01 / 3])
    assert [row["above_zero"] for row in rows] == [True, False]
    assert -0.02 <= rows[1]["bootstrap_low"] < 0.01 / 3 < rows[1]["bootstrap_high"] <= 0.02


PLANTED = {
    "base": (0.03, 0.013),
    "no_impact": (0.0, 0.013),
    "write": (-0.01, 0.013),
    "write_no_impact": (0.01, 0.013),
    "daily": (0.002, 0.013),
    "daily_no_impact": (-0.01, 0.013),
    "users_10": (0.007, 0.013),
    "users_21": (0.015, 0.013),
    "users_63": (0.05, 0.013),
    "users_84": (0.08, 0.013),
    "cost_0": (0.03, 0.0),
    "cost_5": (0.025, 0.065),
    "cost_10": (0.02, 0.13),
    "cost_20": (0.01, 0.26),
    "cost_0_no_impact": (0.0, 0.0),
    "cost_5_no_impact": (0.0, 0.065),
    "cost_10_no_impact": (0.0, 0.13),
    "cost_20_no_impact": (0.0, 0.26),
    "placebo": (0.002, 0.013),
    "write_cost_0_no_impact": (0.01, 0.0),
    "write_cost_5_no_impact": (0.01, 0.065),
    "write_cost_10_no_impact": (0.01, 0.13),
    "write_cost_20_no_impact": (0.01, 0.26),
}


PREDICTED = {"trailing": (0.001, -0.0007, 0.4), "vix": (0.0005, -0.0004, 0.5)}


def synthetic_replications(worlds=40):
    rng = np.random.default_rng(5)
    level = rng.normal(0.05, 0.03, worlds)

    runs = []
    for name, (shift, leland_number) in PLANTED.items():
        pass_through = -0.9 if name.startswith("write") else 0.9


        runs.append(pd.DataFrame({
            "configuration": name,
            "world": np.arange(worlds),
            "failed": False,
            "gap": level + pass_through * leland_number + shift + rng.normal(0, 0.004, worlds),
            "path_premium": 0.025 + 0.5 * shift + rng.normal(0, 0.004, worlds),
            "realised_variance": (1 + 5 * shift) * rng.normal(0.04, 0.002, worlds),
            "predicted_amplification": 1 + 5 * shift,
            "leland_number": leland_number,
        }))

    return pd.concat(runs, ignore_index=True)


def synthetic_prediction(dropped=None):
    rows = []


    for trade_vol, (short_gamma, long_gamma, daily_share) in PREDICTED.items():
        for end_users in (10, 21, 42, 63, 84):
            for live_issues, share in ((1, 1.0), (21, daily_share)):
                rows.append({
                    "trade_vol": trade_vol,
                    "live_issues": live_issues,
                    "end_users": end_users,
                    "short_gamma": share * short_gamma * end_users,
                    "long_gamma": share * long_gamma * end_users,
                    "issues_dropped": 2 if (trade_vol, live_issues, end_users) == dropped else 0,
                })

    return pd.DataFrame(rows)


def write_results(directory, replications, prediction, relative_gap=0.25):
    replications.to_csv(directory / "replications.csv", index=False)
    prediction.to_csv(directory / "prediction.csv", index=False)


    data = {"relative_gap": relative_gap, "relative_gap_non_overlapping": 0.26}
    (directory / "data_summary.json").write_text(json.dumps(data))


@pytest.fixture(scope="module")
def replications():
    table = synthetic_replications()
    failed_run = (table.configuration == "base") & (table.world == 7)
    table.loc[failed_run, ["failed", "gap"]] = [True, 9.0]
    return table


@pytest.fixture(scope="module")
def directory(tmp_path_factory, replications):
    path = tmp_path_factory.mktemp("results")
    write_results(path, replications, synthetic_prediction(dropped=("trailing", 1, 84)))
    return path


@pytest.fixture(scope="module")
def tests(directory):
    return run_tests(directory)


@pytest.fixture(scope="module")
def all_gaps(replications):
    return replications.pivot(index="world", columns="configuration", values="gap")


@pytest.fixture(scope="module")
def gaps(all_gaps):
    return all_gaps.drop(7)


def test_h1_on_the_baseline_footprint(tests, gaps):
    h1 = tests["h1"]
    footprints = gaps["base"] - gaps["no_impact"]

    assert 0.02 < h1["mean_difference"] < 0.04 and h1["verdict"] == "above"
    assert (h1["n"], h1["failed_worlds"], h1["degrees_of_freedom"]) == (39, 1, 38)
    assert h1["standardised"] == pytest.approx(footprints.mean() / footprints.std())
    assert h1["positive_share"] == pytest.approx((footprints > 0).mean())
    assert h1["shapiro_p"] == pytest.approx(stats.shapiro(footprints).pvalue)
    assert h1["wilcoxon_p"] < 0.001
    assert (h1["predicted_low"], h1["predicted_high"]) == pytest.approx((0.021, 0.042))
    assert h1["ratio_to_predicted_low"] == pytest.approx(h1["mean_difference"] / 0.021)
    assert h1["ratio_to_predicted_high"] == pytest.approx(h1["mean_difference"] / 0.042)
    assert h1["share_of_data_gap"] == pytest.approx(h1["mean_difference"] / 0.25)


def test_h2_on_the_writers_footprint(tests, all_gaps):
    h2 = tests["h2"]
    written = all_gaps["write"] - all_gaps["write_no_impact"]

    assert h2["hodges_lehmann"] == pytest.approx(-0.02, abs=0.004) and h2["verdict"] == "below"
    assert (h2["n"], h2["failed_worlds"]) == (40, 0)
    assert h2["skewness"] == pytest.approx(stats.skew(written))
    assert (h2["ci_low"], h2["ci_high"]) == pytest.approx(world_bootstrap(hodges_lehmann, written))
    assert max(h2["sign_test_p"], h2["paired_t_p"]) < 0.001
    assert (h2["predicted_low"], h2["predicted_high"]) == pytest.approx((-0.0294, -0.0168))
    assert h2["ratio_to_predicted_low"] == pytest.approx(h2["hodges_lehmann"] / -0.0294)
    assert h2["ratio_to_predicted_high"] == pytest.approx(h2["hodges_lehmann"] / -0.0168)


def test_h3_on_the_double_differences(tests, gaps):
    h3 = tests["h3"]
    footprints = gaps["base"] - gaps["no_impact"]

    daily_footprints = gaps["daily"] - gaps["daily_no_impact"]
    double = footprints - daily_footprints

    assert h3["beta"] == pytest.approx(0.018, abs=0.004) and h3["p_value"] < 0.001
    assert (h3["n"], h3["failed_worlds"], h3["degrees_of_freedom"]) == (39, 1, 38)
    assert h3["p_value"] == pytest.approx(stats.t.sf(h3["statistic"], 38), rel=1e-6, abs=0)
    assert h3["standard_error"] == pytest.approx(double.std() / np.sqrt(39))
    assert h3["shapiro_p"] == pytest.approx(stats.shapiro(double).pvalue)
    assert (h3["bootstrap_low"], h3["bootstrap_high"]) == pytest.approx(world_bootstrap(np.mean, double))
    assert h3["footprint_single"] == pytest.approx(footprints.mean())
    assert h3["footprint_daily"] == pytest.approx(daily_footprints.mean())
    assert h3["ratio_ci_low"] < h3["ratio"] < h3["ratio_ci_high"]
    assert (h3["predicted_low"], h3["predicted_high"]) == pytest.approx((0.0105, 0.0252))
    assert (h3["predicted_ratio_low"], h3["predicted_ratio_high"]) == pytest.approx((0.4, 0.5))
    assert (h3["predicted_daily_low"], h3["predicted_daily_high"]) == pytest.approx((0.0105, 0.0168))


def test_holm_decisions_of_the_three_tests(tests):
    registered = [tests[name] for name in ("h1", "h2", "h3")]
    assert tests["smallest_effect_of_interest"] == 0.005
    assert all(test["alpha"] == 0.05 and test["rejected"] is True for test in registered)
    assert sorted(test["holm_p_value"] / test["p_value"] for test in registered) == pytest.approx([1, 2, 3])
    assert list(summary_table(tests)["rejected"]) == [True, True, True]


def test_sensitivity_to_size_and_costs(tests):
    market_size, costs = tests["sensitivity_market_size"], tests["sensitivity_costs"]
    predicted_trailing = [row["predicted_trailing"] for row in market_size]
    predicted_vix = [row["predicted_vix"] for row in market_size]

    assert [row["level"] for row in market_size] == [10, 21, 42, 63, 84]
    assert [row["mean"] for row in market_size] == pytest.approx([0.007, 0.015, 0.03, 0.05, 0.08], abs=0.005)
    assert predicted_trailing[:4] == pytest.approx([0.01, 0.021, 0.042, 0.063])
    assert predicted_trailing[4] is None
    assert predicted_vix == pytest.approx([0.005, 0.0105, 0.021, 0.0315, 0.042])

    assert [row["level"] for row in costs] == [0, 1, 5, 10, 20]
    assert [row["mean"] for row in costs] == pytest.approx([0.03, 0.03, 0.025, 0.02, 0.01], abs=0.004)
    assert all(row["bootstrap_low"] < row["mean"] < row["bootstrap_high"] for row in market_size + costs)


def test_secondary_analyses(tests):
    h1, leland, leland_write = tests["h1"], tests["leland"], tests["leland_write"]
    secondary = [tests[name] for name in ("placebo", "path_statistic", "amplification", "leland", "leland_write")]

    assert tests["placebo"]["verdict"] == "negligible"
    assert tests["placebo"]["mean"] == pytest.approx(0.002, abs=0.0015)

    assert tests["path_statistic"]["mean"] == pytest.approx(0.015, abs=0.004)
    assert tests["path_statistic"]["footprint"] == h1["mean_difference"]

    assert tests["amplification"]["mean"] == pytest.approx(0.15, abs=0.03)
    assert tests["amplification"]["predicted"] == pytest.approx(0.15)

    assert leland["ci_low"] < 0.9 < leland["ci_high"]
    assert leland_write["ci_low"] < -0.9 < leland_write["ci_high"] < 0
    assert 2 * leland["slope"] == pytest.approx(leland["ci_low"] + leland["ci_high"])

    assert [entry["n"] for entry in secondary] == [40, 39, 39, 40, 40]
    assert [entry["failed_worlds"] for entry in secondary] == [0, 1, 1, 0, 0]


def test_decomposition_adds_up(tests, gaps):
    h1, decomposition = tests["h1"], tests["decomposition"]
    bars = [decomposition[name] for name in ("break_even", "cost_of_hedging", "footprint")]
    footprint_bar = {"mean": h1["mean_difference"], "ci_low": h1["ci_low"], "ci_high": h1["ci_high"]}

    assert all(list(bar) == ["mean", "ci_low", "ci_high"] for bar in bars)
    assert sum(bar["mean"] for bar in bars) == pytest.approx(decomposition["total"])
    assert decomposition["total"] == pytest.approx(gaps["base"].mean())
    assert decomposition["break_even"]["mean"] == pytest.approx(gaps["cost_0_no_impact"].mean())
    assert decomposition["cost_of_hedging"]["mean"] == pytest.approx(0.9 * 0.013, abs=0.003)
    assert decomposition["footprint"] == footprint_bar
    assert (decomposition["n"], decomposition["failed_worlds"]) == (39, 1)
    assert (decomposition["relative_gap"], decomposition["relative_gap_non_overlapping"]) == (0.25, 0.26)


def test_failed_runs_and_the_written_file(tests, directory):
    assert tests["failed_runs"]["base"] == 1 and tests["failed_runs"]["write"] == 0
    assert list(tests["failed_runs"]) == list(PLANTED)
    assert json.loads((directory / "tests.json").read_text()) == tests


def test_a_prediction_that_dropped_issues_gives_no_range(tmp_path):
    write_results(tmp_path, synthetic_replications(), synthetic_prediction(dropped=("vix", 1, 42)))
    tests = run_tests(tmp_path)
    h1, h2, h3 = tests["h1"], tests["h2"], tests["h3"]
    base_size = tests["sensitivity_market_size"][2]

    assert (h1["predicted_low"], h1["predicted_high"]) == (None, None)
    assert (h1["ratio_to_predicted_low"], h1["ratio_to_predicted_high"]) == (None, None)
    assert (h2["predicted_low"], h2["predicted_high"]) == (None, None)
    assert (h2["ratio_to_predicted_low"], h2["ratio_to_predicted_high"]) == (None, None)
    assert (h3["predicted_low"], h3["predicted_high"]) == (None, None)
    assert (h3["predicted_ratio_low"], h3["predicted_ratio_high"]) == (None, None)

    assert (h3["predicted_daily_low"], h3["predicted_daily_high"]) == pytest.approx((0.0105, 0.0168))
    assert h1["share_of_data_gap"] == pytest.approx(h1["mean_difference"] / 0.25)
    assert base_size["predicted_trailing"] == pytest.approx(0.042) and base_size["predicted_vix"] is None


def test_a_nan_in_the_output_stops_the_run(tmp_path):
    write_results(tmp_path, synthetic_replications(), synthetic_prediction(), relative_gap=float("nan"))

    
    with pytest.raises(ValueError, match="JSON compliant"):
        run_tests(tmp_path)
    assert not (tmp_path / "tests.json").exists()

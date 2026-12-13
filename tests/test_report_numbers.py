import json

import numpy as np
import pandas as pd
import pytest

from analysis.experiments import CONFIGURATIONS, END_USERS, REPLICATIONS_FILE, statistic_names
from analysis.prediction import PREDICTION_FILE
from analysis.report_numbers import as_written, integer, number, p_value, points, prediction, significant, write_all
from analysis.statistics import TESTS_FILE, run_tests
from analysis.stylized_facts import SUMMARY_FILE, data_summary, return_moments
from analysis.validation import VALIDATION_FILE, gbm_rows, heston_row
from config import CALIBRATION_FILE, Config


def test_formatters():
    assert number(1234.567, 2) == "1{,}234.57"
    assert number(-0.0001, 2) == "0.00"
    assert number(-1.25, 2) == r"\ensuremath{-}1.25"

    assert integer(42) == "42"
    assert points(0.0325) == "3.25"

    assert significant(0.0) == "0"
    assert significant(0.01234, 3) == "0.0123"
    assert as_written(0.0001) == "0.0001"

    assert p_value(0.0002) == r"\ensuremath{<}\,0.001"
    assert p_value(0.0423) == "0.0423"

    assert prediction(None) == "--"
    assert prediction(0.025) == "2.50"


def test_formatters_reject_invalid_values():
    with pytest.raises(ValueError):
        integer(1.5)
    with pytest.raises(ValueError):
        number(float("nan"), 2)
    with pytest.raises(ValueError):
        significant(float("inf"))


def build_synthetic_inputs(tmp_path, monkeypatch, dropped_prediction):
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()

    dates = pd.bdate_range("2020-01-02", periods=600)
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0, 0.012, len(dates) - 1)
    prices = 1000.0 * np.exp(np.concatenate([[0.0], np.cumsum(rets)]))
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": prices}).to_csv(data_dir / "sp500.csv", index=False)
    pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": np.full(len(dates), 20.0)}).to_csv(
        data_dir / "vix.csv", index=False
    )

    monkeypatch.setattr("analysis.stylized_facts.DATA_FOLDER", data_dir)
    monkeypatch.setattr("config.RESULTS", results_dir)

    (results_dir / SUMMARY_FILE).write_text(json.dumps(data_summary(), indent=2, allow_nan=False) + "\n")

    moments = return_moments(100 * rets)
    calibration = {
        "estimates": {"fundamentalist_noise": 0.65, "chartist_noise": 2.1},
        "estimated_parameters": ["fundamentalist_noise", "chartist_noise"],
        "empirical": moments,
        "simulated": moments,
        "standard_errors": {key: 0.05 for key in moments},
        "distance": 4.2,
        "moments_off": [],
        "grids": [{"centre": [0.758, 2.087], "half_width": 0.5, "points": 9, "distances": []}],
        "edge_rule_exhausted": False,
        "grid_optimum": {
            "fundamentalist_noise": 0.65,
            "chartist_noise": 2.1,
            "distance": 4.2,
            "moments_off": [],
        },
        "nelder_mead": None,
        "runs": 8,
        "days": len(rets),
        "burn_in": 1260,
    }
    (results_dir / CALIBRATION_FILE).write_text(json.dumps(calibration, indent=2) + "\n")

    pred_rows = []
    for trade_vol in ("trailing", "vix"):
        for end_users in END_USERS:
            for live_issues in (1, 21):
                dropped = 1 if (dropped_prediction and trade_vol == "vix" and live_issues == 1 and end_users == 42) else 0
                pred_rows.append({
                    "trade_vol": trade_vol,
                    "live_issues": live_issues,
                    "end_users": end_users,
                    "strength": 0.05 * end_users / 42,
                    "mean_ratio": 0.06,
                    "max_ratio": 0.35,
                    "short_gamma": 0.02 if live_issues == 1 else 0.008,
                    "long_gamma": -0.015,
                    "issues_dropped": dropped,
                    "variance_amplification": 0.12,
                })
    pd.DataFrame(pred_rows).to_csv(results_dir / PREDICTION_FILE, index=False)

    stat_cols = statistic_names(Config())
    rep_rows = []
    for cfg_name in CONFIGURATIONS:
        for world in range(32):
            row = {"configuration": cfg_name, "world": world, "failed": False}
            for col in stat_cols:
                row[col] = 0.05 if col != "multiple_root_share" else 0.0
            row["gap"] = (0.04 if cfg_name == "base" else 0.01) + rng.normal(0.0, 0.004)
            if cfg_name == "write":
                row["gap"] = -0.02 + rng.normal(0.0, 0.004)
            row["realised_variance"] = 0.04 + rng.normal(0.0, 0.002)
            row["predicted_amplification"] = 1.1
            row["leland_number"] = 0.0 if "cost_0" in cfg_name else 0.013
            rep_rows.append(row)
    pd.DataFrame(rep_rows).to_csv(results_dir / REPLICATIONS_FILE, index=False)

    short = Config(steps=420, burn_in=210)
    val_rows = gbm_rows(0, short) + [heston_row(0, short)] + gbm_rows(1, short) + [heston_row(1, short)]
    pd.DataFrame(val_rows).to_csv(results_dir / VALIDATION_FILE, index=False)

    run_tests(results_dir)

    exploratory = {
        "footprints": {"gap": {"mean": 0.04}, "exposure_weighted_gap": {"mean": 0.03}, "path_premium": {"mean": 0.02}},
        "no_learning": {"mean": -0.001, "ci_low": -0.002, "ci_high": 0.0005},
    }
    (results_dir / "exploratory.json").write_text(json.dumps(exploratory) + "\n")

    garch = {
        "estimates": {"alpha": 0.1, "beta": 0.85},
        "gap_impact_on": 0.03,
        "gap_impact_off": 0.01,
        "footprint": {"mean": 0.02, "ci_low": 0.01, "ci_high": 0.03, "n": 32},
    }
    (results_dir / "garch.json").write_text(json.dumps(garch) + "\n")
    return results_dir


def test_write_all_writes_every_number_and_table(tmp_path, monkeypatch):
    results_dir = build_synthetic_inputs(tmp_path, monkeypatch, dropped_prediction=True)
    output_dir = tmp_path / "generated"

    write_all(results=results_dir, output=output_dir)

    expected_files = {"numbers.tex", "agents.tex", "parameters.tex", "moments.tex", "tests.tex", "sensitivity.tex"}
    assert {path.name for path in output_dir.glob("*.tex")} == expected_files

    numbers_tex = (output_dir / "numbers.tex").read_text()

    assert r"\newcommand{\hOnePredictedHigh}{--}" in numbers_tex
    assert r"\newcommand{\garchFootprintMean}{2.00}" in numbers_tex
    assert r"\newcommand{\exploratoryPathShare}{50}" in numbers_tex
    assert r"\newcommand{\exploratoryWeightingShare}{25}" in numbers_tex
    assert r"\newcommand{\exploratoryRemainderShare}{25}" in numbers_tex


def test_tables_show_each_effect_with_its_own_interval(tmp_path, monkeypatch):
    results_dir = build_synthetic_inputs(tmp_path, monkeypatch, dropped_prediction=False)
    output_dir = tmp_path / "generated"

    write_all(results=results_dir, output=output_dir)

    tests = json.loads((results_dir / TESTS_FILE).read_text())
    summary, sensitivity = ((output_dir / name).read_text() for name in ("tests.tex", "sensitivity.tex"))

    for hypothesis, estimate in (("h1", "mean_difference"), ("h2", "hodges_lehmann"), ("h3", "beta")):
        effect, low, high = (points(tests[hypothesis][key]) for key in (estimate, "ci_low", "ci_high"))
        assert f"{effect} & [{low}, {high}]" in summary

    for level in tests["sensitivity_market_size"] + tests["sensitivity_costs"]:
        effect, low, high = (points(level[key]) for key in ("mean", "ci_low", "ci_high"))
        assert f"{effect} & [{low}, {high}]" in sensitivity

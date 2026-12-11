import json

import numpy as np
import pandas as pd
import pytest

from analysis.experiments import CONFIGURATIONS, END_USERS, REPLICATIONS_FILE, statistic_names
from analysis.prediction import PREDICTION_FILE
from analysis.report_numbers import (
    as_written,
    basis_points,
    in_words,
    integer,
    number,
    optional,
    p_value,
    points,
    prediction,
    significant,
    write_all,
)
from analysis.statistics import run_tests
from analysis.stylized_facts import SUMMARY_FILE, data_summary, return_moments
from analysis.validation import VALIDATION_FILE, gbm_rows, heston_row
from config import CALIBRATION_FILE, Config


def test_formatters():
    assert number(1234.567, 2) == r"1\,234.57"
    assert number(-0.0001, 2) == "0.00"
    assert number(-1.25, 2) == r"\ensuremath{-}1.25"
    assert integer(42) == "42"
    assert points(0.0325) == "3.25"
    assert basis_points(0.0005) == "5.00"
    assert significant(0.0) == "0"
    assert significant(0.01234, 3) == "0.0123"
    assert as_written(0.0001) == "0.0001"
    assert p_value(0.0002) == r"\ensuremath{<}\,0.001"
    assert p_value(0.0423) == "0.0423"
    assert prediction(None) == "---"
    assert prediction(0.025) == "2.50"
    assert optional(significant, None) == "---"
    assert in_words([]) == "none"
    assert in_words(["a"]) == "a"
    assert in_words(["a", "b", "c"]) == "a, b and c"


def test_formatters_reject_invalid_values():
    with pytest.raises(ValueError):
        integer(1.5)
    with pytest.raises(ValueError):
        number(float("nan"), 2)
    with pytest.raises(ValueError):
        significant(float("inf"))


def build_synthetic_inputs(tmp_path, monkeypatch, nelder_mead=None, multiple_root_share=0.0, dropped_prediction=False):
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
        "nelder_mead": nelder_mead,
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
                row[col] = 0.05 if col != "multiple_root_share" else multiple_root_share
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
        "worlds": 32,
        "failed_worlds": 0,
        "impact_on": {"gap": 0.04, "exposure_weighted_gap": 0.03, "path_premium": 0.02},
        "impact_off": {"gap": 0.01, "exposure_weighted_gap": 0.005, "path_premium": 0.002},
        "footprints": {
            key: {"mean": 0.03 - 0.005 * i, "ci_low": 0.01, "ci_high": 0.04, "n": 32}
            for i, key in enumerate(("gap", "exposure_weighted_gap", "path_premium"))
        },
        "amplification": {
            key: {"mean": 0.1, "ci_low": 0.05, "ci_high": 0.15, "n": 32}
            for key in ("realised", "orders", "within_run", "order_weighted")
        },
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


def test_write_all_handles_optional_nelder_mead_zero_roots_and_dropped_predictions(tmp_path, monkeypatch):
    results_dir = build_synthetic_inputs(
        tmp_path,
        monkeypatch,
        nelder_mead=None,
        multiple_root_share=0.0,
        dropped_prediction=True,
    )
    output_dir = tmp_path / "generated"

    write_all(results=results_dir, output=output_dir)

    expected_files = {"numbers.tex", "parameters.tex", "moments.tex", "tests.tex", "sensitivity.tex", "validation.tex", "code_map.tex"}
    assert {path.name for path in output_dir.glob("*.tex")} == expected_files

    numbers_tex = (output_dir / "numbers.tex").read_text()
    assert r"\newcommand{\calibrationNelderMeadEvaluations}{0}" in numbers_tex
    assert r"\newcommand{\runUsersEightyFourMultipleRootShare}{0}" in numbers_tex
    assert r"\newcommand{\hOneRatioToPredictedHigh}{---}" in numbers_tex
    assert r"\newcommand{\hThreePredictedRatioLow}{---}" in numbers_tex
    assert r"\newcommand{\garchFootprintMean}{2.00}" in numbers_tex

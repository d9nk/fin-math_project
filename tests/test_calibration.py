from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.calibration import (SEED, best_on_edge, best_point, coarse_search, distance, four_parameter_search, grid, grid_row, moment_errors, moments_off, point_distance, run_candidates, run_moments, simulated_moments)
from analysis.stylized_facts import return_moments
from config import Config
from model.simulation import simulate


def test_distance_is_zero_at_the_data():
    moments = {"mean_abs": 0.8, "ac1": -0.1}
    errors = {"mean_abs": 0.5, "ac1": 1.0 / 3.0}


    assert distance(moments, moments, errors) == 0.0
    assert distance({"mean_abs": 1.0, "ac1": -0.1}, moments, errors) == pytest.approx(0.16)


def test_grid_is_centred():
    points = grid((2.0, 4.0), 0.5, 3)
    assert len(points) == 9 and (2.0, 4.0) in points and (1.0, 6.0) in points


def test_bootstrap_errors_are_positive():
    returns = np.random.default_rng(0).standard_normal(3000)
    errors = moment_errors(returns, resamples=50)

    assert len(errors) == 9 and all(value > 0 for value in errors.values())


def test_moments_off_ignores_the_return_autocorrelation():
    empirical = {"mean_abs": 0.8, "ac1": -0.1, "hill": 2.8}
    errors = {"mean_abs": 0.05, "ac1": 0.02, "hill": 0.2}
    simulated = {"mean_abs": 0.895, "ac1": 0.0, "hill": 3.22}


    assert moments_off(simulated, empirical, errors) == ["hill"]


def test_a_failed_run_makes_the_distance_infinite(monkeypatch):
    def no_clearing_price(config, seed):
        raise RuntimeError("no clearing price")

    moments = {"mean_abs": 0.8, "ac1": -0.1}
    errors = {"mean_abs": 0.5, "ac1": 1.0 / 3.0}
    parameters = {"fundamentalist_noise": 0.758, "chartist_noise": 2.087}
    monkeypatch.setattr("analysis.calibration.simulate", no_clearing_price)


    failed = run_moments(parameters, 0, 400)

    assert failed is None

    assert point_distance([moments, moments], moments, errors) == 0.0
    assert point_distance([moments, failed], moments, errors) == np.inf

    row = grid_row(parameters, [moments, failed], moments, errors)
    assert row == {**parameters, "distance": None, "failed_runs": 1}


def test_simulated_moments_are_reproducible():
    moments = simulated_moments(0.758, 2.087, runs=2, days=400)


    assert simulated_moments(0.758, 2.087, runs=2, days=400) == moments
    assert len(moments) == 9 and all(np.isfinite(value) for value in moments.values())
    assert simulated_moments(0.758, 1.5, runs=2, days=400)["mean_abs"] != moments["mean_abs"]


def moments_of_the_parameters(candidates, runs, days):

    return [[{"mean_abs": candidate["fundamentalist_noise"], "hill": candidate["chartist_noise"]}] * runs for candidate in candidates]


def test_the_edge_rule_moves_the_coarse_grid_at_most_three_times(monkeypatch):
    monkeypatch.setattr("analysis.calibration.run_candidates", moments_of_the_parameters)
    empirical = {"mean_abs": 0.0, "hill": 2.087}
    errors = {"mean_abs": 1.0, "hill": 1.0}

    grids = coarse_search((0.758, 2.087), empirical, errors, 1, 10)

    assert [entry["centre"][0] for entry in grids] == pytest.approx([0.758, 0.379, 0.1895, 0.09475])
    assert [entry["centre"][1] for entry in grids] == pytest.approx([2.087] * 4)
    assert all(len(entry["distances"]) == 81 for entry in grids)
    assert best_on_edge(grids[-1]) and best_point(grids[-1]) == pytest.approx((0.047375, 2.087))


def test_the_best_point_skips_points_whose_runs_failed():
    rows = [
        {"fundamentalist_noise": 0.1, "chartist_noise": 1.0, "distance": None, "failed_runs": 1},
        {"fundamentalist_noise": 0.2, "chartist_noise": 1.0, "distance": 5.0, "failed_runs": 0},
        {"fundamentalist_noise": 0.3, "chartist_noise": 1.0, "distance": 3.0, "failed_runs": 0},
    ]

    assert best_point({"centre": [0.2, 1.0], "distances": rows}) == (0.3, 1.0)

    with pytest.raises(RuntimeError, match="every point of the grid centred on"):
        best_point({"centre": [0.2, 1.0], "distances": rows[:1]})


def test_one_run_gives_the_moments_of_the_returns_after_the_burn_in():
    parameters = {"fundamentalist_noise": 0.5, "chartist_noise": 2.0}
    config = replace(Config(), steps=Config().burn_in + 400, **parameters)
    returns = simulate(config, [SEED, 3]).log_return.values[config.burn_in:]

    
    assert run_moments(parameters, 3, 400) == return_moments(100 * returns)


def test_every_point_is_simulated_with_the_same_seeds(monkeypatch):
    seeds = []

    def recording_simulate(config, seed):
        seeds.append((config.chartist_noise, seed))
        raise RuntimeError("no clearing price")

    monkeypatch.setattr("analysis.calibration.simulate", recording_simulate)
    monkeypatch.setattr("analysis.calibration.ProcessPoolExecutor", lambda: nullcontext(SimpleNamespace(map=map)))
    candidates = [{"fundamentalist_noise": 0.5, "chartist_noise": noise} for noise in (1.5, 2.5)]

    results = run_candidates(candidates, 3, 100)
    assert results == [[None, None, None], [None, None, None]]

    first = [seed for noise, seed in seeds if noise == 1.5]
    second = [seed for noise, seed in seeds if noise == 2.5]
    assert first == second == [[SEED, 0], [SEED, 1], [SEED, 2]]


def test_a_search_that_does_not_improve_keeps_the_two_grid_estimates(monkeypatch):
    def far_from_the_data(candidates, runs, days):
        return [[{"mean_abs": 10.0}] * runs for _ in candidates]

    monkeypatch.setattr("analysis.calibration.run_candidates", far_from_the_data)
    start = {"fundamentalist_noise": 0.04, "chartist_noise": 4.2, "herding": 1.79, "misalignment": 18.43}

    estimates, record = four_parameter_search(start, 50.0, {"mean_abs": 0.0}, {"mean_abs": 1.0}, 2, 10)

    assert estimates == {"fundamentalist_noise": 0.04, "chartist_noise": 4.2}
    assert record["distance_after"] == 100.0 and record["distance_before"] == 50.0
    assert record["failed_runs"] == 0 and record["evaluations"] > 0

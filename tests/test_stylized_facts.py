import numpy as np
import pytest

from analysis.stylized_facts import (autocorrelation, smoothed_acf, hill_index, excess_kurtosis, absolute_to_deviation, forward_realised_variance, relative_gap)


def test_moments_of_reference_samples():
    rng = np.random.default_rng(1)
    normal = rng.standard_normal(20000)
    assert abs(autocorrelation(normal, 1)) < 0.05
    assert abs(excess_kurtosis(normal)) < 0.15

    pareto = rng.pareto(3.0, 200000) + 1.0
    assert hill_index(pareto) == pytest.approx(3.0, abs=0.3)


def test_smoothed_acf_uses_neighbouring_lags():
    x = np.random.default_rng(2).standard_normal(5000)
    assert smoothed_acf(x, 5) == pytest.approx(np.mean([autocorrelation(x, k) for k in (4, 5, 6)]))
    assert smoothed_acf(x, 1) == pytest.approx(np.mean([autocorrelation(x, k) for k in (1, 2)]))


def test_forward_realised_variance():
    returns = np.full(30, 0.01)
    rv = forward_realised_variance(returns, 21)
    assert rv[0] == pytest.approx(252 * 0.0001)
    assert np.isnan(rv[-1]) and np.isnan(rv[9]) and not np.isnan(rv[8])


def test_relative_gap_skips_missing_days():
    implied = np.array([0.04, np.nan, 0.04])
    realised = np.array([0.02, 0.50, 0.06])
    assert relative_gap(implied, realised) == pytest.approx(0.0)


def test_absolute_to_deviation_of_normal_returns():
    returns = np.random.default_rng(3).standard_normal(210000)
    assert absolute_to_deviation(returns) == pytest.approx(np.sqrt(2 / np.pi), abs=0.005)
    assert absolute_to_deviation(returns, 21) == pytest.approx(np.sqrt(2 / np.pi), abs=0.02)


def test_absolute_to_deviation_sums_whole_periods():
    ratio = absolute_to_deviation([1.0, 1.0, -3.0, -3.0, 5.0], 2)
    assert ratio == pytest.approx(4.0 / np.std([2.0, -6.0], ddof=1))


def test_degenerate_inputs_return_nan_cleanly():
    assert np.isnan(hill_index(np.zeros(50)))
    assert np.isnan(relative_gap([0.04, 0.05], [0.0, 0.0]))

import numpy as np
import pytest

from model.black_scholes import implied_vol
from model.heston import heston_call, heston_path


def test_lecture_examples():
    assert heston_call(100, 100, 1.0, 0.04, 2.0, 0.04, 1e-6, -0.7, r=0.02) == pytest.approx(8.9161, abs=1e-3)
    assert heston_call(100, 100, 1.0, 0.04, 2.0, 0.04, 0.3, -0.7, r=0.02) == pytest.approx(8.6860, abs=2e-3)


def test_lecture_smile():
    for K, expected in ((90.0, 0.2093), (100.0, 0.1941), (110.0, 0.1802)):
        price = heston_call(100, K, 1.0, 0.04, 2.0, 0.04, 0.3, -0.7, r=0.02)
        assert implied_vol(price, 100, K, 0.02, 1.0) == pytest.approx(expected, abs=3e-4)


def test_path_has_zero_drift_and_the_right_variance():
    ends, variances = [], []
    
    for seed in range(200):
        prices, variance = heston_path(252, 0.04, 2.0, 0.04, 0.3, -0.7, seed)
        ends.append(prices[-1])
        variances.append(variance.mean())

    assert np.mean(ends) == pytest.approx(100.0, abs=5.0)
    assert np.mean(variances) == pytest.approx(0.04, abs=0.006)
    assert np.min(prices) > 0


def test_path_shape_start_and_seed():
    prices, variance = heston_path(30, 0.09, 2.0, 0.04, 0.3, -0.7, 1)
    again, _ = heston_path(30, 0.09, 2.0, 0.04, 0.3, -0.7, 1)

    assert len(prices) == len(variance) == 31
    assert (prices[0], variance[0]) == (100.0, 0.09)
    assert np.array_equal(prices, again)


def test_variance_without_noise_reverts_to_theta():
    _, variance = heston_path(252, 0.09, 2.0, 0.04, 0.0, -0.7, 1)
    assert variance[-1] == pytest.approx(0.04 + 0.05 * np.exp(-2.0), abs=1e-4)


def test_returns_and_variance_changes_have_correlation_rho():
    prices, variance = heston_path(2000, 0.04, 2.0, 0.04, 0.3, -0.7, 1)
    assert np.corrcoef(np.diff(np.log(prices)), np.diff(variance))[0, 1] == pytest.approx(-0.7, abs=0.05)


def test_log_price_carries_the_half_variance_correction():
    ends = [heston_path(252, 1.0, 2.0, 1.0, 0.0, 0.0, seed)[0][-1] for seed in range(200)]
    assert np.mean(np.log(np.array(ends) / 100.0)) == pytest.approx(-0.5, abs=0.25)


def test_level_between_v0_and_theta():
    for T, expected in ((1 / 12, 0.2084), (5.0, 0.2858)):
        price = heston_call(100, 100, T, 0.04, 2.0, 0.09, 0.3, -0.7, r=0.02)
        assert implied_vol(price, 100, 100, 0.02, T) == pytest.approx(expected, abs=3e-4)

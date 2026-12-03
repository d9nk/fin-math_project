import numpy as np
import pytest

from model.black_scholes import bs_price, bs_delta, bs_gamma, implied_vol


def test_course_base_case():
    assert bs_price(100, 100, 0.05, 0.2, 1.0, "call") == pytest.approx(10.450584, abs=1e-6)
    assert bs_price(100, 100, 0.05, 0.2, 1.0, "put") == pytest.approx(5.573526, abs=1e-6)
    assert bs_delta(100, 100, 0.05, 0.2, 1.0) == pytest.approx(0.636831, abs=1e-6)
    assert bs_gamma(100, 100, 0.05, 0.2, 1.0) == pytest.approx(0.018762, abs=1e-6)


def test_zero_rate_at_the_money():
    assert bs_price(100, 100, 0.0, 0.2, 1.0) == pytest.approx(7.965567, abs=1e-5)
    assert bs_price(100, 100, 0.0, 0.2, 1.0, "put") == pytest.approx(7.965567, abs=1e-5)


def test_parity_on_arrays():
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    gap = bs_price(100, K, 0.05, 0.2, 1.0, "call") - bs_price(100, K, 0.05, 0.2, 1.0, "put")
    assert np.allclose(gap, 100 - K * np.exp(-0.05), atol=1e-12)


def test_greeks_match_finite_differences():
    price = lambda s: bs_price(s, 100, 0.0, 0.25, 0.3, "put")
    delta = (price(95 + 1e-4) - price(95 - 1e-4)) / 2e-4
    gamma = (price(95.01) - 2 * price(95) + price(94.99)) / 1e-4

    assert bs_delta(95, 100, 0.0, 0.25, 0.3, "put") == pytest.approx(delta, abs=1e-6)
    assert bs_gamma(95, 100, 0.0, 0.25, 0.3) == pytest.approx(gamma, abs=1e-5)


def test_implied_volatility_round_trip_and_bounds():
    for kind in ("call", "put"):
        for K in (90.0, 100.0, 110.0):
            price = bs_price(100, K, 0.0, 0.2, 21 / 252, kind)
            assert implied_vol(price, 100, K, 0.0, 21 / 252, kind) == pytest.approx(0.2, abs=1e-8)

    assert np.isnan(implied_vol(120.0, 100, 100, 0.0, 1.0))


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        bs_price(100, 100, 0.0, 0.2, 1.0, "straddle")

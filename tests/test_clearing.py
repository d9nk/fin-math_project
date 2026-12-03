import numpy as np
import pytest

from model.clearing import clear_log_price


def test_without_hedging_the_price_follows_the_impact_rule():
    assert clear_log_price(4.6, 42.0, lambda price: 0.0, 21000.0) == pytest.approx(4.6 + 42.0 / 21000.0, abs=1e-10)
    assert clear_log_price(4.6, 0.0, lambda price: 0.0, 21000.0) == 4.6


def test_small_shock_is_amplified_by_the_feedback_ratio():
    start = np.exp(4.6)
    slope = 0.2 * 21000.0 / start
    move = clear_log_price(4.6, 1.0, lambda price: slope * (price - start), 21000.0) - 4.6
    assert move == pytest.approx((1.0 / 21000.0) / (1 - 0.2), rel=1e-3)


def test_contrarian_hedging_dampens():
    start = np.exp(4.6)
    hedge = lambda price: -0.2 * 21000.0 / start * (price - start)
    move = clear_log_price(4.6, 1.0, hedge, 21000.0) - 4.6

    assert move == pytest.approx((1.0 / 21000.0) / (1 + 0.2), rel=1e-3)


def test_unstable_start_jumps_to_the_first_root_in_the_direction_of_the_excess():
    start = np.exp(4.6)
    hedge = lambda price: 600.0 * np.tanh((price - start) / 0.5)
    p = clear_log_price(4.6, 1.0, hedge, 21000.0)

    assert 1.0 + hedge(np.exp(p)) - 21000.0 * (p - 4.6) == pytest.approx(0.0, abs=1e-6)
    assert 0.02 < p - 4.6 < 0.03


def test_first_of_several_roots_in_the_direction_of_the_excess():
    start = np.exp(4.6)
    hedge = lambda price: 600.0 * (np.tanh((price - start - 1.5) / 0.5) + np.tanh(3.0))
    p = clear_log_price(4.6, 1.0, hedge, 21000.0)

    assert 1.0 + hedge(np.exp(p)) - 21000.0 * (p - 4.6) == pytest.approx(0.0, abs=1e-6)
    assert 0 < p - 4.6 < 0.001


def test_failure_is_loud():
    start = np.exp(4.6)

    
    with pytest.raises(RuntimeError):
        clear_log_price(4.6, 1.0, lambda price: 1e9 * (price - start), 21000.0)


def test_negative_order_moves_the_price_down():
    new_log_price = clear_log_price(4.6, -42.0, lambda price: 0.0, 21000.0)
    assert new_log_price == pytest.approx(4.6 - 42.0 / 21000.0, abs=1e-10)


def test_unstable_start_jumps_down_for_a_negative_order():
    start = np.exp(4.6)
    hedge = lambda price: 600.0 * np.tanh((price - start) / 0.5)

    new_log_price = clear_log_price(4.6, -1.0, hedge, 21000.0)
    excess = -1.0 + hedge(np.exp(new_log_price)) - 21000.0 * (new_log_price - 4.6)

    assert excess == pytest.approx(0.0, abs=1e-6)
    assert -0.03 < new_log_price - 4.6 < -0.02

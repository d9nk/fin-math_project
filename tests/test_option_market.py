from dataclasses import replace

import numpy as np
import pytest

from model.option_book import Expiry
from model.option_market import Dealers, EndUsers, clearing_quote, historical_variance


def expiry(profit=0.02, forecasts=(0.05, 0.04), dealer_lots=(1.0, 0.0)):
    return Expiry(variance=0.04, premium=2.0, payoff=0.0, exposure=2.0, profit=profit, weighted_variance=0.03, realised_variance=0.03, dealer_lots=np.array(dealer_lots), user_lots=np.array([1.0]), dealer_forecasts=np.array(forecasts))


def test_buyers_are_served_by_the_cheapest_half():
    price, trades = clearing_quote(np.array([0.05, 0.03, 0.04, 0.06]), 1)
    assert price == 0.04 and trades.tolist() == [False, True, True, False]


def test_writers_are_served_by_the_highest_bids():
    price, trades = clearing_quote(np.array([0.05, 0.03, 0.04, 0.06]), -1)
    assert price == 0.05 and trades.tolist() == [True, False, False, True]


def test_historical_variance_is_definition_8_5():
    returns = np.tile([0.01, -0.01], 30)
    variance = historical_variance(returns, np.array([10, 60]))
    assert variance[0] == pytest.approx(252 * 0.0001 * 10 / 9)
    assert variance[1] == pytest.approx(252 * 0.0001 * 60 / 59)


def test_forecast_needs_a_full_window():
    with pytest.raises(ValueError):
        historical_variance(np.zeros(20), np.array([10, 60]))


def test_dealer_learns_the_break_even_multiple():
    dealers = Dealers(2, 30, 30, 0, np.random.default_rng(0))
    dealers.learn(expiry(), 1, 1.0)
    assert dealers.multiplier[0] == pytest.approx(0.6)
    assert dealers.multiplier[1] == pytest.approx(0.75)
    assert dealers.wealth.tolist() == pytest.approx([0.02, 0.0])

    dealers.learn(expiry(), 1, 1.0)
    assert dealers.multiplier[0] == pytest.approx(0.6)


def test_long_dealers_learn_from_the_other_side():
    dealers = Dealers(2, 30, 30, 0, np.random.default_rng(0))
    dealers.learn(expiry(), -1, 1.0)
    assert dealers.multiplier[0] == pytest.approx(1.0)


def test_prior_pulls_the_multiplier_towards_one():
    dealers = Dealers(1, 30, 30, 4, np.random.default_rng(0))
    dealers.learn(expiry(forecasts=(0.05,), dealer_lots=(1.0,)), 1, 1.0)
    assert dealers.multiplier[0] == pytest.approx((4 * 0.10 + 0.06) / (5 * 0.10))


def test_single_expiry_date_and_daily_rolls():
    single = EndUsers(42, 24, 21, 21)
    assert len(single.rolling(0)) == 42 and len(single.rolling(5)) == 0 and len(single.rolling(21)) == 42

    daily = EndUsers(42, 24, 21, 1)
    assert daily.rolling(0).tolist() == [0, 21] and daily.rolling(1).tolist() == [1, 22]
    assert daily.rolling(21).tolist() == [0, 21]


def test_users_settle_against_dealers():
    users = EndUsers(1, 24, 21, 21)
    users.settle(expiry(), 1, 2.0)
    assert users.wealth[0] == pytest.approx(2.0 * 1.0 * (0.0 - 2.0))


def test_historical_variance_removes_the_mean():
    returns = np.random.default_rng(5).normal(0.01, 0.012, 60)
    variance = historical_variance(returns, np.array([10, 60]))
    assert variance[0] == pytest.approx(252 * np.var(returns[-10:], ddof=1))
    assert variance[1] == pytest.approx(252 * np.var(returns, ddof=1))


def test_ties_and_an_odd_number_of_dealers():
    quotes = np.array([0.04, 0.04, 0.04, 0.04, 0.03, 0.05])
    price, trades = clearing_quote(quotes, 1)
    assert price == 0.04 and np.flatnonzero(trades).tolist() == [0, 1, 4]

    price, trades = clearing_quote(quotes, -1)
    assert price == 0.04 and np.flatnonzero(trades).tolist() == [0, 1, 5]

    price, trades = clearing_quote(quotes[:5], 1)
    assert price == 0.04 and np.flatnonzero(trades).tolist() == [0, 4]

    price, trades = clearing_quote(quotes[:5], -1)
    assert price == 0.04 and np.flatnonzero(trades).tolist() == [0, 1]


def test_writers_settle_with_the_opposite_sign():
    users = EndUsers(1, 24, 21, 21)
    users.settle(replace(expiry(), payoff=5.0), -1, 2.0)
    assert users.wealth[0] == pytest.approx(-2.0 * 1.0 * (5.0 - 2.0))


def test_sums_accumulate_without_decay():
    dealers = Dealers(2, 30, 30, 0, np.random.default_rng(0))
    second = replace(expiry(profit=-0.03, forecasts=(0.02, 0.06), dealer_lots=(0.0, 3.0)),
                     variance=0.09, exposure=3.0)

    dealers.learn(expiry(), 1, 2.0)
    dealers.learn(second, 1, 2.0)
    numerator = 2.0 * (0.04 - 0.02 / 2.0) + 3.0 * (0.09 + 0.03 / 3.0)

    assert dealers.multiplier[0] == pytest.approx(numerator / (2.0 * 0.05 + 3.0 * 0.02))
    assert dealers.multiplier[1] == pytest.approx(numerator / (2.0 * 0.04 + 3.0 * 0.06))
    assert dealers.wealth.tolist() == pytest.approx([2.0 * 1.0 * 0.02, 2.0 * 3.0 * -0.03])


def test_quotes_are_multiplier_times_forecasts():
    dealers = Dealers(2, 30, 30, 0, np.random.default_rng(0))
    dealers.learn(expiry(), 1, 1.0)
    assert dealers.quotes(np.array([0.05, 0.02])).tolist() == pytest.approx([0.6 * 0.05, 0.75 * 0.02])

import numpy as np
import pytest

from analysis.stylized_facts import forward_realised_variance
from analysis.validation import gbm_path
from config import Config
from model.black_scholes import bs_delta
from model.simulation import simulate, summarise

SHORT = Config(steps=630, burn_in=210)
FIRST_AUCTION_ROW = 62
SECOND_AUCTION_ROW = 83


def test_hedge_flow_is_the_change_of_the_hedge_between_auctions():
    log = simulate(SHORT, 1, prices=gbm_path(630, 0.194, 1))
    no_auction = log.issue_lots.values[1:] == 0
    change = np.diff(log.hedge_position.values)

    assert np.allclose(change[no_auction], log.hedge_flow.values[1:][no_auction], rtol=0, atol=1e-9)
    assert (log.hedge_flow[log.issue_lots > 0] == 0).all()
    assert log.hedge_flow.abs().max() > 1


def test_auction_sees_the_returns_up_to_its_own_day_and_no_later_one():
    path = gbm_path(630, 0.194, 1)
    later, same_day = path.copy(), path.copy()
    later[64:] *= 1.05
    same_day[63:] *= 1.05

    first_auction = simulate(SHORT, 1, prices=path).implied_variance.iloc[FIRST_AUCTION_ROW]

    assert simulate(SHORT, 1, prices=later).implied_variance.iloc[FIRST_AUCTION_ROW] == first_auction
    assert simulate(SHORT, 1, prices=same_day).implied_variance.iloc[FIRST_AUCTION_ROW] != first_auction


def test_issue_is_struck_at_the_price_of_its_auction_day():
    path = gbm_path(630, 0.194, 1)
    log = simulate(SHORT, 1, prices=path)

    volatility = np.sqrt(log.implied_variance.iloc[FIRST_AUCTION_ROW])
    at_issue = bs_delta(path[63], path[63], 0.0, volatility, 21 / 252, "put")
    next_day = bs_delta(path[64], path[63], 0.0, volatility, 20 / 252, "put")

    assert log.hedge_position.iloc[FIRST_AUCTION_ROW] == pytest.approx(1008 * at_issue, rel=1e-12)
    assert log.hedge_position.iloc[FIRST_AUCTION_ROW + 1] == pytest.approx(1008 * next_day, rel=1e-12)


def test_an_expiry_is_learned_before_the_auction_of_the_same_day():
    path = gbm_path(630, 0.194, 4)
    free = simulate(Config(steps=630, burn_in=210, cost_rate=0.0), 4, prices=path).implied_variance
    costly = simulate(Config(steps=630, burn_in=210, cost_rate=0.002), 4, prices=path).implied_variance

    assert costly.iloc[FIRST_AUCTION_ROW] == free.iloc[FIRST_AUCTION_ROW]
    assert costly.iloc[SECOND_AUCTION_ROW] > free.iloc[SECOND_AUCTION_ROW]


def test_dealers_learn_the_cost_of_hedging():
    path = gbm_path(630, 0.194, 4)
    free_config = Config(steps=630, burn_in=210, cost_rate=0.0)
    costly_config = Config(steps=630, burn_in=210, cost_rate=0.002)

    free = summarise(simulate(free_config, 4, prices=path), free_config)
    costly = summarise(simulate(costly_config, 4, prices=path), costly_config)

    assert 0.5 * costly["leland_number"] < costly["gap"] - free["gap"] < 1.5 * costly["leland_number"]


def test_expired_sums_carry_the_variance_of_the_life_of_the_issue():
    log = simulate(SHORT, 2, prices=gbm_path(630, 0.194, 2))
    realised = forward_realised_variance(log.log_return.values, 21)

    expiry_rows = np.flatnonzero(log.expired_exposure.values > 0)
    assert np.array_equal(expiry_rows, np.arange(83, 630, 21))

    plain = log.expired_plain.values[expiry_rows] / log.expired_exposure.values[expiry_rows]
    assert np.allclose(plain, realised[expiry_rows - 21], rtol=1e-12, atol=0)


def test_cycle_variances_split_the_realised_variance_by_day_of_the_cycle():
    log = simulate(SHORT, 3, prices=gbm_path(630, 0.194, 3))
    summary = summarise(log, SHORT)

    cycle = [summary[f"cycle_variance_{day}"] for day in range(21)]
    assert np.mean(cycle) == pytest.approx(summary["realised_variance"], rel=1e-12)

    auction_days = np.arange(231, 631, 21)
    on_auction_days = 252 * np.mean(log.log_return.values[auction_days - 1] ** 2)
    assert summary["cycle_variance_0"] == pytest.approx(on_auction_days, rel=1e-12)


def test_a_failed_auction_stops_the_run(monkeypatch):
    def failed_quote(quotes, side):
        return float("nan"), np.zeros(len(quotes), dtype=bool)

    monkeypatch.setattr("model.simulation.clearing_quote", failed_quote)
    with pytest.raises(RuntimeError, match="the auction of day 63 cleared at variance nan"):
        simulate(SHORT, 1, prices=gbm_path(630, 0.194, 1))

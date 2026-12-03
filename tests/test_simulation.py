from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from analysis.validation import gbm_path
from config import Config
from model.clearing import clear_log_price
from model.option_market import historical_variance
from model.simulation import simulate
from model.speculators import Speculators

SHORT = replace(Config(), steps=840, burn_in=420)
QUIET = replace(SHORT, hedging_pressure=0.0)
SPOT_COLUMNS = ["fundamentalist_share", "net_order", "noise_fundamentalist", "noise_chartist"]


def log_prices(log, config):
    return np.log(np.concatenate([[config.start_price], log.price.values]))


def test_without_impact_the_option_market_does_not_touch_the_price():
    plain = simulate(QUIET, 3)
    other = simulate(replace(QUIET, cost_rate=0.002, end_user_side="write", issue_every=1), 3)
    assert np.array_equal(plain.price.values, other.price.values)


def test_impact_changes_the_path_but_not_the_noise():
    plain = simulate(QUIET, 3)
    active = simulate(SHORT, 3)

    assert not np.array_equal(plain.price.values, active.price.values)
    assert np.array_equal(plain.noise_fundamentalist.values, active.noise_fundamentalist.values)
    assert np.array_equal(plain.noise_chartist.values, active.noise_chartist.values)


def test_without_impact_the_number_of_end_users_does_not_matter():
    plain = simulate(QUIET, 3)
    crowded = simulate(replace(QUIET, end_users=84), 3)
    assert np.array_equal(plain.price.values, crowded.price.values)
    assert np.array_equal(plain.implied_variance.values, crowded.implied_variance.values, equal_nan=True)


def test_more_end_users_mean_stronger_feedback():
    base = simulate(SHORT, 4)
    crowded = simulate(replace(SHORT, end_users=84), 4)


    assert crowded.feedback_bound.iloc[SHORT.burn_in:].mean() > 1.5 * base.feedback_bound.iloc[SHORT.burn_in:].mean()


def test_sign_of_the_feedback_ratio():
    buy = simulate(SHORT, 4)
    write = simulate(replace(SHORT, end_user_side="write"), 4)


    assert buy.feedback_ratio.iloc[SHORT.burn_in:].mean() > 0
    assert write.feedback_ratio.iloc[SHORT.burn_in:].mean() < 0


def test_shares_stay_inside_the_committed_bounds():
    log = simulate(SHORT, 5)
    assert log.fundamentalist_share.min() >= 30 / 210 - 1e-12
    assert log.fundamentalist_share.max() <= 180 / 210 + 1e-12


def test_placebo_amplifies_by_the_given_ratio():
    plain = simulate(QUIET, 6)
    placebo = simulate(QUIET, 6, amplification=np.full(SHORT.steps, 0.2))
    assert placebo.log_return.iloc[0] == pytest.approx(plain.log_return.iloc[0] / 0.8)


def test_same_seed_same_log():
    assert simulate(SHORT, 8).equals(simulate(SHORT, 8))


def test_run_starts_at_the_start_price_and_logs_every_day():
    log = simulate(QUIET, 2)
    first_price = QUIET.start_price * np.exp(log.net_order.iloc[0] / QUIET.depth)

    assert len(log) == QUIET.steps
    assert log.price.iloc[0] == pytest.approx(first_price, rel=1e-12)
    assert log[SPOT_COLUMNS].notna().all().all()


def test_without_impact_the_price_moves_by_the_net_order_over_the_depth():
    log = simulate(QUIET, 2)
    moves = np.diff(log_prices(log, QUIET))
    assert np.allclose(moves, log.net_order.values / QUIET.depth, rtol=0, atol=1e-12)


def test_with_impact_the_market_clears_with_the_hedging_orders():
    for pressure in (1.0, 0.5):
        config = replace(SHORT, hedging_pressure=pressure)
        log = simulate(config, 2)
        hedge_orders = pressure * config.contract_multiplier * log.hedge_flow.values
        excess = log.net_order.values + hedge_orders - config.depth * np.diff(log_prices(log, config))

        assert np.allclose(excess, 0.0, rtol=0, atol=1e-6)
        assert np.abs(hedge_orders).max() > 1


def test_net_order_is_the_sum_of_the_orders_at_the_log_prices_of_the_start_of_the_day():
    log = simulate(SHORT, 2)
    prices = log_prices(log, SHORT)

    today = prices[:-1]
    yesterday = np.concatenate([[prices[0]], prices[:-2]])
    fundamentalist_order = SHORT.fundamentalist_strength * (prices[0] - today) + log.noise_fundamentalist.values
    chartist_order = SHORT.chartist_strength * (today - yesterday) + log.noise_chartist.values
    share = log.fundamentalist_share.values
    expected = SHORT.speculators * (share * fundamentalist_order + (1 - share) * chartist_order)

    assert np.allclose(log.net_order.values, expected, rtol=0, atol=1e-8)


def test_rules_are_chosen_from_the_share_and_the_log_price_of_the_start_of_the_day():
    log = simulate(SHORT, 2)
    prices = log_prices(log, SHORT)

    replay = np.random.default_rng(np.random.SeedSequence(2).spawn(2)[0])
    committed = SHORT.committed_fundamentalists
    share = (committed + np.sum(replay.random(SHORT.switchers) < 0.5)) / SHORT.speculators

    for day in range(1, SHORT.steps + 1):
        assert log.fundamentalist_share.iloc[day - 1] == pytest.approx(share, abs=1e-12)
        assert replay.normal(0.0, SHORT.fundamentalist_noise) == log.noise_fundamentalist.iloc[day - 1]
        assert replay.normal(0.0, SHORT.chartist_noise) == log.noise_chartist.iloc[day - 1]

        misalignment = (prices[day - 1] - prices[0]) ** 2
        index = SHORT.predisposition + SHORT.herding * (2 * share - 1) + SHORT.misalignment * misalignment
        chosen = np.sum(replay.random(SHORT.switchers) < expit(SHORT.choice_intensity * index))
        share = (committed + chosen) / SHORT.speculators


def test_orders_are_settled_at_the_new_price(monkeypatch):
    settled = []
    settle = Speculators.settle

    def recording_settle(self, orders, price):
        settled.append((orders.sum(), price))
        settle(self, orders, price)

    monkeypatch.setattr(Speculators, "settle", recording_settle)
    log = simulate(SHORT, 2)

    assert np.array_equal([price for _, price in settled], log.price.values)
    assert np.array_equal([net_order for net_order, _ in settled], log.net_order.values)


def test_placebo_divides_the_move_of_each_day_by_one_minus_the_ratio_of_that_day():
    ratios = np.linspace(0.0, 0.5, SHORT.steps)


    for config in (QUIET, SHORT):
        log = simulate(config, 6, amplification=ratios)
        moves = np.diff(log_prices(log, config))
        assert np.allclose(moves * (1 - ratios), log.net_order.values / config.depth, rtol=0, atol=1e-12)


def test_placebo_with_zero_amplification_is_the_run_without_impact():
    plain = simulate(QUIET, 6)
    placebo = simulate(SHORT, 6, amplification=np.zeros(SHORT.steps))


    assert np.array_equal(plain.price.values, placebo.price.values)


def test_before_the_first_auction_hedging_impact_changes_nothing():
    plain = simulate(QUIET, 3).price.values
    active = simulate(SHORT, 3).price.values


    assert np.allclose(plain[:SHORT.market_open], active[:SHORT.market_open], rtol=1e-12, atol=0)
    assert plain[SHORT.market_open] != active[SHORT.market_open]


def test_hedge_flow_is_the_change_of_the_hedge_between_auctions_in_a_full_run():
    log = simulate(SHORT, 2)
    no_auction = log.issue_lots.values[1:] == 0
    change = np.diff(log.hedge_position.values)


    assert np.allclose(change[no_auction], log.hedge_flow.values[1:][no_auction], rtol=0, atol=1e-9)


def test_without_impact_the_number_of_dealers_does_not_matter():
    plain = simulate(QUIET, 3)
    fewer = simulate(replace(QUIET, dealers=24), 3)


    assert np.array_equal(plain.price.values, fewer.price.values)
    assert np.array_equal(plain.fundamentalist_share.values, fewer.fundamentalist_share.values)


def test_a_failed_clearing_stops_the_run():
    with pytest.raises(RuntimeError, match="no clearing price"):
        simulate(replace(SHORT, hedging_pressure=1e4), 1)


def test_on_a_given_path_the_spot_market_is_bypassed():
    path = gbm_path(SHORT.steps, 0.194, 1)
    log = simulate(SHORT, 1, prices=path)

    assert log[SPOT_COLUMNS].isna().all().all()
    assert np.array_equal(log.price.values, path[1:])
    assert simulate(SHORT, 1, prices=path, amplification=np.full(SHORT.steps, 0.2)).equals(log)


def test_a_path_of_the_wrong_length_is_rejected():


    with pytest.raises(ValueError):
        simulate(SHORT, 1, prices=gbm_path(SHORT.steps - 1, 0.194, 1))
    with pytest.raises(ValueError):
        simulate(SHORT, 1, prices=gbm_path(SHORT.steps + 1, 0.194, 1))


def test_a_placebo_ratio_of_one_or_more_stops_the_run():
    for ratio in (1.0, 1.5, np.nan):
        ratios = np.zeros(SHORT.steps)
        ratios[100] = ratio
        
        with pytest.raises(RuntimeError, match="no clearing price on day 101"):
            simulate(QUIET, 6, amplification=ratios)


def test_an_amplification_series_of_the_wrong_length_is_rejected():
    with pytest.raises(ValueError):
        simulate(QUIET, 6, amplification=np.zeros(SHORT.steps - 1))
    with pytest.raises(ValueError):
        simulate(QUIET, 6, amplification=np.zeros(SHORT.steps + 1))
    with pytest.raises(ValueError):
        simulate(SHORT, 1, prices=gbm_path(SHORT.steps, 0.194, 1), amplification=np.zeros(SHORT.steps - 1))


def test_dealers_draw_their_windows_from_the_second_child_of_the_seed():
    log = simulate(SHORT, 5, prices=gbm_path(SHORT.steps, 0.194, 1))

    replay = np.random.default_rng(np.random.SeedSequence(5).spawn(2)[1])
    windows = replay.integers(SHORT.window_low, SHORT.window_high + 1, size=SHORT.dealers)
    forecasts = historical_variance(log.log_return.values[:SHORT.market_open], windows, SHORT.days_per_year)
    first_auction = log.implied_variance.iloc[SHORT.market_open - 1]

    assert first_auction == pytest.approx(np.sort(forecasts)[SHORT.dealers // 2 - 1], rel=1e-12)


def test_small_orders_follow_the_feedback_formula(monkeypatch):
    amount = 0.02
    responses = []

    def recording_clearing(log_price, net_order, hedge_demand, depth):
        up = clear_log_price(log_price, net_order + amount, hedge_demand, depth)
        down = clear_log_price(log_price, net_order - amount, hedge_demand, depth)
        responses.append(depth * (up - down) / (2 * amount))
        return clear_log_price(log_price, net_order, hedge_demand, depth)

    monkeypatch.setattr("model.simulation.clear_log_price", recording_clearing)
    for config in (SHORT, replace(SHORT, end_user_side="write")):
        responses.clear()
        log = simulate(config, 2)
        assert np.allclose(responses, 1 / (1 - log.feedback_ratio.values), rtol=1e-5, atol=0)

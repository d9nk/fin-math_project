from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from config import Config
from model.simulation import simulate
from model.speculators import Speculators


def test_committed_agents_bound_the_shares():
    config = replace(Config(), misalignment=1e9)
    agents = Speculators(config, np.random.default_rng(0))
    agents.choose_rules(np.log(config.start_price) + 0.1)
    assert agents.fundamentalist_share == pytest.approx(180 / 210)

    config = replace(Config(), predisposition=-1e9)
    agents = Speculators(config, np.random.default_rng(0))
    agents.choose_rules(np.log(config.start_price))
    assert agents.fundamentalist_share == pytest.approx(30 / 210)


def test_orders_without_noise():
    config = replace(Config(), fundamentalist_noise=0.0, chartist_noise=0.0)
    agents = Speculators(config, np.random.default_rng(1))

    p_star = np.log(config.start_price)
    orders = agents.orders(p_star - 0.05, p_star - 0.07)
    f = agents.fundamentalist

    assert np.allclose(orders[f], 0.12 * 0.05)
    assert np.allclose(orders[~f], 1.50 * 0.02)


def test_settlement_moves_positions_and_cash():
    agents = Speculators(Config(), np.random.default_rng(2))
    agents.settle(np.ones(210), 50.0)
    assert np.all(agents.position == 1.0) and np.all(agents.cash == -50.0)


def test_random_stream_does_not_depend_on_prices():
    config = Config()
    first = Speculators(config, np.random.default_rng(3))
    second = Speculators(config, np.random.default_rng(3))
    p_star = np.log(config.start_price)

    for day in range(5):
        first.orders(p_star, p_star)
        first.choose_rules(p_star)
        second.orders(p_star + 0.2, p_star - 0.1)
        second.choose_rules(p_star + 0.2)

        assert first.noise == second.noise


def test_noise_enters_the_orders_in_the_order_of_the_draws():
    config = Config()
    agents = Speculators(config, np.random.default_rng(4))

    replay = np.random.default_rng(4)
    replay.random(config.switchers)
    first_draw = replay.normal(0.0, config.fundamentalist_noise)
    second_draw = replay.normal(0.0, config.chartist_noise)

    p_star = np.log(config.start_price)
    orders = agents.orders(p_star - 0.05, p_star - 0.07)
    fundamentalists = agents.fundamentalist

    assert agents.noise == (first_draw, second_draw)
    assert np.allclose(orders[fundamentalists], 0.12 * 0.05 + first_draw)
    assert np.allclose(orders[~fundamentalists], 1.50 * 0.02 + second_draw)


def paper_recursion(config, seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    rng.random(config.switchers)

    fundamental = np.log(config.start_price)
    log_prices = [fundamental, fundamental]
    share = 0.5

    for _ in range(config.steps):
        previous, current = log_prices[-2:]
        fundamentalist_demand = (config.fundamentalist_strength * (fundamental - current) + rng.normal(0.0, config.fundamentalist_noise))


        chartist_demand = (config.chartist_strength * (current - previous) + rng.normal(0.0, config.chartist_noise))
        demand = share * fundamentalist_demand + (1 - share) * chartist_demand
        log_prices.append(current + config.price_impact * demand)

        index = (config.predisposition + config.herding * (2 * share - 1) + config.misalignment * (current - fundamental) ** 2)
        share = expit(config.choice_intensity * index)
        
        rng.random(config.switchers)

    return np.array(log_prices[2:])


def test_many_switchers_follow_the_paper():
    paper = replace(Config(), steps=300, committed_fundamentalists=0, committed_chartists=0, hedging_pressure=0.0)
    distances = {}


    for switchers in (200_000, 2_000):
        config = replace(paper, switchers=switchers)
        log_prices = np.log(simulate(config, 1).price.values)
        distances[switchers] = np.abs(log_prices - paper_recursion(config, 1)).max()

    assert distances[200_000] < 0.001
    assert distances[2_000] > distances[200_000]

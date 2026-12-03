import numpy as np
import pytest

from model.black_scholes import bs_price, bs_gamma
from model.option_book import OptionBook


def issue_one(book, price=100.0, variance=0.04):
    book.issue(price, variance, np.array([1.0]), np.array([1.0]), np.array([variance]))


def run_path(book, path, start=100.0):
    previous, expired = start, []

    for price in path:
        expired += book.advance(previous, price)
        previous = price

    return expired


def test_flat_path_returns_the_premium():
    book = OptionBook(21, 252, 1, 0.0)
    issue_one(book)

    expired = run_path(book, np.full(21, 100.0))

    assert len(expired) == 1
    assert expired[0].payoff == 0.0
    assert expired[0].profit == pytest.approx(bs_price(100, 100, 0.0, 0.2, 21 / 252, "put"))
    assert expired[0].exposure > 0
    assert expired[0].weighted_variance == 0.0 and expired[0].realised_variance == 0.0


def test_variances_on_a_constant_absolute_return():
    book = OptionBook(21, 252, 1, 0.0)
    issue_one(book)

    steps = np.where(np.arange(21) % 2 == 0, 0.01, -0.01)
    expired = run_path(book, 100.0 * np.exp(np.cumsum(steps)))

    assert expired[0].weighted_variance == pytest.approx(252 * 0.0001)
    assert expired[0].realised_variance == pytest.approx(252 * 0.0001)


def test_gamma_bound_dominates_gamma_exposure():
    book = OptionBook(21, 252, 1, 0.0)
    issue_one(book)


    for price in (90.0, 100.0, 110.0):
        assert book.gamma_bound() >= abs(book.gamma_exposure(price))


def test_hedge_demand_follows_the_sign_of_gamma():
    short = OptionBook(21, 252, 1, 0.0)
    issue_one(short)


    assert short.hedge_demand(101.0) > short.hedge_demand(100.0) > short.hedge_demand(99.0)
    assert short.gamma_exposure(100.0) > 0

    long = OptionBook(21, 252, -1, 0.0)
    issue_one(long)


    assert long.hedge_demand(101.0) < long.hedge_demand(100.0) < long.hedge_demand(99.0)
    assert long.gamma_exposure(100.0) < 0


def test_last_day_issue_stays_out_of_clearing():
    book = OptionBook(1, 252, 1, 0.0)
    issue_one(book)


    assert book.hedge_demand(80.0) == 0.0 and book.gamma_exposure(100.0) == 0.0


def test_costs_reduce_the_dealer_result():
    path = 100.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.012, 21)))
    results = []

    for rate in (0.0, 0.001):
        book = OptionBook(21, 252, 1, rate)
        issue_one(book)
        results.append(run_path(book, path)[0].profit)

    assert results[1] < results[0]


def test_put_seller_pays_the_payoff():
    book = OptionBook(1, 252, 1, 0.0)
    issue_one(book)


    assert book.advance(100.0, 90.0)[0].payoff == pytest.approx(10.0)


def test_hedged_put_and_hedged_call_are_the_same_position():
    path = 100.0 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.012, 21)))
    short_put = OptionBook(21, 252, 1, 0.0)
    issue_one(short_put)
    long_call = OptionBook(21, 252, -1, 0.0)
    issue_one(long_call)

    assert run_path(long_call, path)[0].profit == pytest.approx(-run_path(short_put, path)[0].profit, abs=1e-9)


def test_dealer_stock_positions_add_up():
    book = OptionBook(21, 252, 1, 0.0)
    book.issue(100.0, 0.04, np.array([2.0, 0.0, 1.0]), np.array([3.0]), np.full(3, 0.04))
    book.advance(100.0, 103.0)

    assert book.stock_positions().sum() == pytest.approx(book.hedge_position)
    assert book.stock_positions()[1] == 0.0


def test_unknown_side_is_rejected():
    for side in (0, 2, "buy"):
        with pytest.raises(ValueError):
            OptionBook(21, 252, side, 0.0)


def test_exposure_on_a_flat_path():
    book = OptionBook(21, 252, 1, 0.0)
    issue_one(book)

    expired = run_path(book, np.full(21, 100.0))
    days_left = np.arange(21, 0, -1)
    expected = np.sum(0.5 * bs_gamma(100, 100, 0.0, 0.2, days_left / 252) * 100 ** 2 / 252)

    assert expired[0].exposure == pytest.approx(expected, rel=1e-12)


def test_two_staggered_issues_expire_in_turn():
    path = 100.0 * np.exp(-0.01 * np.arange(1, 32))
    book = OptionBook(21, 252, 1, 0.0)
    issue_one(book)

    
    assert run_path(book, path[:10]) == []

    issue_one(book, price=path[9])
    assert book.open_lots == 2
    assert run_path(book, path[10:20], start=path[9]) == []

    first = book.advance(path[19], path[20])
    assert len(first) == 1 and first[0].payoff == pytest.approx(100.0 - path[20])
    assert book.open_lots == 1

    assert run_path(book, path[21:30], start=path[20]) == []
    second = book.advance(path[29], path[30])
    assert len(second) == 1 and second[0].payoff == pytest.approx(path[9] - path[30])
    assert book.open_lots == 0

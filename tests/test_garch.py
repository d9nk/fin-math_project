import numpy as np
import pytest

from analysis.garch import fit_garch, negative_log_likelihood
from config import Config
from model.garch import GarchDealers, garch_forecast, garch_variances
from model.simulation import simulate


def garch_returns(alpha, beta, days, seed, long_run=1e-4):
    rng = np.random.default_rng(seed)
    returns = np.empty(days)
    variance = long_run

    for day in range(days):
        returns[day] = np.sqrt(variance) * rng.standard_normal()
        variance = long_run * (1 - alpha - beta) + alpha * returns[day] ** 2 + beta * variance

    return returns


def test_variance_follows_the_recursion():
    returns = np.array([0.01, 0.03])
    long_run = np.mean(returns ** 2)

    first = 0.1 * long_run + 0.1 * 0.01 ** 2 + 0.8 * long_run
    second = 0.1 * long_run + 0.1 * 0.03 ** 2 + 0.8 * first

    assert garch_variances(returns, 0.1, 0.8) == pytest.approx([long_run, first, second])


def test_returns_of_one_size_keep_the_variance_at_its_long_run_level():
    returns = np.array([0.01, -0.01] * 50)

    assert garch_variances(returns, 0.1, 0.85) == pytest.approx(np.full(101, 1e-4))
    assert garch_forecast(returns, 0.1, 0.85, 21) == pytest.approx(252 * 1e-4)


def test_one_day_forecast_is_the_next_conditional_variance():
    returns = garch_returns(0.1, 0.85, 500, seed=0)

    assert garch_forecast(returns, 0.1, 0.85, 1) == pytest.approx(252 * garch_variances(returns, 0.1, 0.85)[-1])


def test_forecast_returns_to_the_long_run_variance_with_the_horizon():
    returns = np.append(np.full(200, 0.01), 0.05)
    long_run = 252 * np.mean(returns ** 2)

    next_day = garch_forecast(returns, 0.1, 0.85, 1)
    month = garch_forecast(returns, 0.1, 0.85, 21)
    far = garch_forecast(returns, 0.1, 0.85, 5000)

    assert next_day > month > far > long_run
    assert far == pytest.approx(long_run, rel=0.02)


def test_fit_recovers_the_parameters_of_a_simulated_series():
    estimates = fit_garch(garch_returns(0.1, 0.85, 20000, seed=1))

    assert estimates["alpha"] == pytest.approx(0.1, abs=0.02)
    assert estimates["beta"] == pytest.approx(0.85, abs=0.03)


def test_likelihood_rejects_parameters_outside_the_stationary_region():
    returns = garch_returns(0.1, 0.85, 200, seed=2)

    assert negative_log_likelihood((0.3, 0.8), returns) == np.inf
    assert negative_log_likelihood((-0.1, 0.5), returns) == np.inf


def test_garch_dealers_share_one_forecast():
    returns = garch_returns(0.1, 0.85, 300, seed=3)
    dealers = GarchDealers(0.1, 0.85, 21, 6, 10, 60, 1, np.random.default_rng(0))

    forecasts = dealers.forecasts(returns)

    assert forecasts.shape == (6,)
    assert np.all(forecasts == garch_forecast(returns, 0.1, 0.85, 21))


def test_market_runs_with_garch_dealers():
    garch = simulate(Config(steps=420, burn_in=210, dealer_forecast="garch", garch_alpha=0.1, garch_beta=0.85), [0, 0])
    window = simulate(Config(steps=420, burn_in=210), [0, 0])

    sold = garch.implied_variance.dropna().to_numpy()
    sold_by_window = window.implied_variance.dropna().to_numpy()

    assert len(sold) == len(sold_by_window)
    assert np.all(sold > 0)
    assert not np.allclose(sold, sold_by_window)


def test_without_impact_the_forecast_does_not_change_the_price():
    settings = {"steps": 420, "burn_in": 210, "hedging_pressure": 0.0}

    garch = simulate(Config(dealer_forecast="garch", garch_alpha=0.1, garch_beta=0.85, **settings), [0, 0])
    window = simulate(Config(**settings), [0, 0])

    assert np.array_equal(garch.price, window.price)


def test_invalid_garch_settings_are_rejected():
    with pytest.raises(ValueError):
        Config(dealer_forecast="ewma")

    with pytest.raises(ValueError):
        Config(garch_alpha=0.3, garch_beta=0.8)

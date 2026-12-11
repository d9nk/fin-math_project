import numpy as np
import pandas as pd

from analysis.stylized_facts import forward_realised_variance, relative_gap
from model.clearing import clear_log_price
from model.garch import GarchDealers
from model.option_book import OptionBook
from model.option_market import Dealers, EndUsers, clearing_quote
from model.speculators import Speculators

COLUMNS = [
    "price", "log_return", "implied_variance", "issue_lots", "open_lots", "hedge_position",
    "gamma_exposure", "feedback_ratio", "feedback_bound",
    "fundamentalist_share", "net_order", "hedge_flow", "noise_fundamentalist", "noise_chartist",
    "expired_profit", "expired_exposure", "expired_weighted", "expired_plain",
]


NO_SPOT_MARKET = {
    "fundamentalist_share": np.nan,
    "net_order": np.nan,
    "noise_fundamentalist": np.nan,
    "noise_chartist": np.nan,
}


NO_AUCTION = {"implied_variance": np.nan, "issue_lots": 0}


def next_log_price(day, log_price, net_order, book, amplification, config):
    if amplification is not None:
        ratio = amplification[day - 1]
        if not ratio < 1:
            raise RuntimeError(f"no clearing price on day {day}: the amplification ratio is {ratio}")
        

        return log_price + net_order / config.depth / (1 - ratio)

    if config.hedging_pressure == 0:
        return log_price + net_order / config.depth

    def hedge_orders(price):
        return config.hedging_pressure * config.contract_multiplier * book.hedge_demand(price)

    return clear_log_price(log_price, net_order, hedge_orders, config.depth)


def trade_spot(day, log_prices, speculators, book, amplification, config):
    previous_log_price, log_price = log_prices[-2:]
    orders = speculators.orders(log_price, previous_log_price)
    net_order = orders.sum()

    new_log_price = next_log_price(day, log_price, net_order, book, amplification, config)
    new_price = np.exp(new_log_price)

    spot_market = {
        "fundamentalist_share": speculators.fundamentalist_share,
        "net_order": net_order,
        "noise_fundamentalist": speculators.noise[0],
        "noise_chartist": speculators.noise[1],
    }

    speculators.settle(orders, new_price)
    speculators.choose_rules(log_price)
    log_prices.append(new_log_price)

    return new_price, spot_market


def hedging_feedback(book, price, config):
    scale = config.hedging_pressure * config.contract_multiplier / config.depth
    gamma_exposure = book.gamma_exposure(price)

    return {
        "hedge_flow": book.hedge_demand(price),
        "gamma_exposure": gamma_exposure,
        "feedback_ratio": scale * gamma_exposure,
        "feedback_bound": scale * book.gamma_bound(),
    }


def expired_sums(expiries):
    sums = {"expired_profit": 0.0, "expired_exposure": 0.0, "expired_weighted": 0.0, "expired_plain": 0.0}


    for expiry in expiries:
        lots = expiry.dealer_lots.sum()
        sums["expired_profit"] += lots * expiry.profit
        sums["expired_exposure"] += lots * expiry.exposure
        sums["expired_weighted"] += lots * expiry.exposure * expiry.weighted_variance
        sums["expired_plain"] += lots * expiry.exposure * expiry.realised_variance

    return sums


def is_auction_day(day, config):
    return day >= config.market_open and (day - config.market_open) % config.issue_every == 0


def hold_auction(day, price, history, dealers, end_users, book, config):
    forecasts = dealers.forecasts(history)
    variance, trades = clearing_quote(dealers.quotes(forecasts), config.side)


    if not 0 < variance < np.inf:
        raise RuntimeError(f"the auction of day {day} cleared at variance {variance}")

    dealer_lots = trades * config.lots_per_dealer
    user_lots = np.zeros(config.end_users, dtype=int)
    user_lots[end_users.rolling(day - config.market_open)] = end_users.lots_per_user
    book.issue(price, variance, dealer_lots, user_lots, forecasts)

    return {"implied_variance": variance, "issue_lots": dealer_lots.sum()}


def make_dealers(config, rng):
    arguments = (config.dealers, config.window_low, config.window_high, config.prior_issues, rng, config.days_per_year)

    if config.dealer_forecast == "garch":
        return GarchDealers(config.garch_alpha, config.garch_beta, config.option_days, *arguments)

    return Dealers(*arguments)


def simulate(config, seed, prices=None, amplification=None):
    if prices is not None and len(prices) != config.steps + 1:
        raise ValueError(f"{config.steps} days need {config.steps + 1} prices, got {len(prices)}")
    if amplification is not None and len(amplification) != config.steps:
        raise ValueError(f"{config.steps} days need as many amplification ratios, got {len(amplification)}")

    spot_seed, dealer_seed = np.random.SeedSequence(seed).spawn(2)
    speculators = Speculators(config, np.random.default_rng(spot_seed))
    dealers = make_dealers(config, np.random.default_rng(dealer_seed))


    end_users = EndUsers(config.end_users, config.lots_per_user, config.option_days, config.issue_every)
    book = OptionBook(config.option_days, config.days_per_year, config.side, config.cost_rate)

    history, rows = [], []
    price = config.start_price if prices is None else prices[0]
    log_prices = [np.log(price)] * 2

    for day in range(1, config.steps + 1):
        if prices is None:
            new_price, spot_market = trade_spot(day, log_prices, speculators, book, amplification, config)
        else:
            new_price, spot_market = prices[day], NO_SPOT_MARKET

        hedging = hedging_feedback(book, new_price, config)
        expiries = book.advance(price, new_price)


        for expiry in expiries:
            dealers.learn(expiry, config.side, config.contract_multiplier)
            end_users.settle(expiry, config.side, config.contract_multiplier)

        history.append(np.log(new_price / price))
        auction = NO_AUCTION


        if is_auction_day(day, config):
            auction = hold_auction(day, new_price, history, dealers, end_users, book, config)

        rows.append({
            "price": new_price,
            "log_return": history[-1],
            "open_lots": book.open_lots,
            "hedge_position": book.hedge_position,
            **auction,
            **hedging,
            **spot_market,
            **expired_sums(expiries),
        })


        price = new_price

    return pd.DataFrame(rows)[COLUMNS]


def analysed_auction_days(config):
    last_issue_day = config.steps - config.option_days
    days = [day for day in range(config.burn_in, last_issue_day + 1) if is_auction_day(day, config)]


    return np.array(days, dtype=int)


def cycle_variances(log, config):
    days = np.arange(config.burn_in + 1, config.steps + 1)
    cycle_days = (days - config.market_open) % config.option_days
    squared_returns = log.log_return.values[config.burn_in:] ** 2

    variances = {}


    for cycle_day in range(config.option_days):
        mean_square = np.mean(squared_returns[cycle_days == cycle_day])
        variances[f"cycle_variance_{cycle_day}"] = config.days_per_year * mean_square

    return variances


def issue_variances(log, config):
    auction_rows = analysed_auction_days(config) - 1
    implied = log.implied_variance.values[auction_rows]
    forward = forward_realised_variance(log.log_return.values, config.option_days, config.days_per_year)


    return implied, forward[auction_rows]


def summarise(log, config):
    implied, realised = issue_variances(log, config)
    after = log.iloc[config.burn_in:]
    returns = after.log_return.values

    
    feedback_ratio = after.feedback_ratio.values
    feedback_bound = after.feedback_bound.values

    realised_volatility = np.sqrt(config.days_per_year) * np.std(returns, ddof=1)
    leland_number = np.sqrt(2 / np.pi) * 2 * config.cost_rate / (realised_volatility * np.sqrt(config.dt))

    return {
        "gap": relative_gap(implied, realised),
        "issues": len(implied),
        "mean_implied_volatility": np.mean(np.sqrt(implied)),
        "mean_realised_volatility": np.mean(np.sqrt(realised)),
        "realised_volatility": realised_volatility,
        "leland_number": leland_number,
        "dealer_edge": after.expired_profit.values.sum() / after.expired_exposure.values.sum(),
        "path_premium": after.expired_weighted.values.sum() / after.expired_plain.values.sum() - 1,
        "mean_feedback_ratio": np.mean(feedback_ratio),
        "max_feedback_ratio": np.max(feedback_ratio),
        "max_feedback_bound": np.max(feedback_bound),
        "multiple_root_share": np.mean(feedback_bound >= 1),
        "realised_variance": config.days_per_year * np.mean(returns ** 2),
        "predicted_amplification": np.mean(1 / (1 - feedback_ratio[feedback_ratio < 1]) ** 2),
        **cycle_variances(log, config),
    }

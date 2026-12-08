from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from config import RESULTS, Config
from model.black_scholes import implied_vol
from model.heston import heston_call, heston_path
from model.option_book import INTEREST_RATE
from model.simulation import analysed_auction_days, issue_variances, simulate, summarise


VALIDATION_FILE = "validation.csv"
VOLATILITY = Config().reference_volatility
HESTON = {"kappa": 5.0, "theta": VOLATILITY ** 2, "xi": 0.4, "rho": -0.7}
SIDES = ("buy", "write")
SIDE_SIGNS = {"buy": 1, "write": -1}
SIDE_NAMES = {"buy": "buyers", "write": "writers"}
WORLD_NAMES = {"gbm": "GBM", "heston": "Heston"}
COST_RATES = (0.0, 0.0005, 0.002)
GAP = "gap"
DEALERS_PROFIT = "dealers' profit"
CHANGE_OF_THE_GAP = "change of the gap"
IMPLIED_VOLATILITY = "implied volatility"
STATISTICS = ("gap", "leland_number", "dealer_edge", "path_premium", "mean_implied_volatility")
SET_BY_THE_WORLDS = ("end_user_side", "cost_rate")


def gbm_path(steps, volatility, seed, start_price=100.0, days_per_year=252):


    dt = 1.0 / days_per_year
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(-0.5 * volatility ** 2 * dt, volatility * np.sqrt(dt), steps)


    return start_price * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))


def heston_reference(prices, variances, config):
    years = config.option_days / config.days_per_year
    volatilities = []


    for day in analysed_auction_days(config):
        call = heston_call(prices[day], prices[day], years, variances[day], r=INTEREST_RATE, **HESTON)
        volatilities.append(implied_vol(call, prices[day], prices[day], INTEREST_RATE, years))

    return np.array(volatilities)


def world_row(world, config, replication, summary, reference_volatility, reference_gap):
    return {
        "world": world,
        "side": config.end_user_side,
        "cost_rate": config.cost_rate,
        "replication": replication,
        **{name: summary[name] for name in STATISTICS},
        "reference_volatility": reference_volatility,
        "reference_gap": reference_gap,
    }


def gbm_rows(replication, defaults):
    prices = gbm_path(defaults.steps, VOLATILITY, replication, defaults.start_price, defaults.days_per_year)
    rows = []


    for side in SIDES:
        for cost_rate in COST_RATES:
            config = replace(defaults, end_user_side=side, cost_rate=cost_rate)
            log = simulate(config, replication, prices=prices)

            summary = summarise(log, config)

            _, realised = issue_variances(log, config)
            reference_gap = VOLATILITY ** 2 * len(realised) / np.sum(realised) - 1
            rows.append(world_row("gbm", config, replication, summary, VOLATILITY, reference_gap))

    return rows


def heston_row(replication, defaults):
    config = replace(defaults, end_user_side="buy", cost_rate=0.0)
    prices, variances = heston_path(config.steps, VOLATILITY ** 2, seed=replication, start_price=config.start_price,
                                    days_per_year=config.days_per_year, **HESTON)

    log = simulate(config, replication, prices=prices)
    summary = summarise(log, config)

    reference = heston_reference(prices, variances, config)
    _, realised = issue_variances(log, config)

    reference_gap = np.sum(reference ** 2) / np.sum(realised) - 1

    return world_row("heston", config, replication, summary, np.mean(reference), reference_gap)


def known_answer_replication(replication, defaults):
    return gbm_rows(replication, defaults) + [heston_row(replication, defaults)]


def run_worlds(replications=100, **overrides):
    fixed = [name for name in overrides if name in SET_BY_THE_WORLDS]

    if fixed:
        raise ValueError(f"the known-answer worlds set {fixed} themselves")

    defaults = replace(Config(), **overrides)


    with ProcessPoolExecutor() as pool:
        rows_by_replication = list(pool.map(known_answer_replication, range(replications), [defaults] * replications))

    return pd.DataFrame([row for rows in rows_by_replication for row in rows])


def mean_and_error(values):
    return np.mean(values), np.std(values, ddof=1) / np.sqrt(len(values))


def leland_ratio_and_error(costly, free):
    difference = costly.gap - free.gap
    mean_difference, error = mean_and_error(difference.values)
    mean_leland_number = np.mean(costly.leland_number.values)


    return mean_difference / mean_leland_number, error / mean_leland_number


def single_check(world, side, cost_rate, quantity, measured, known):
    return {"world": world, "side": side, "cost": round(10_000 * cost_rate), "quantity": quantity, "measured": measured, "known": known}


def known_answer_checks(worlds):
    runs = worlds.set_index(["world", "side", "cost_rate", "replication"]).sort_index()
    checks = []


    for side in SIDES:
        free = runs.loc[("gbm", side, 0.0)]
        no_profit = pd.Series(0.0, index=free.index)


        checks.append(single_check("gbm", side, 0.0, GAP, free.gap, free.reference_gap))
        checks.append(single_check("gbm", side, 0.0, DEALERS_PROFIT, free.dealer_edge, no_profit))

        for cost_rate in COST_RATES[1:]:
            costly = runs.loc[("gbm", side, cost_rate)]
            known_change = SIDE_SIGNS[side] * costly.leland_number
            ratio, error = leland_ratio_and_error(costly, free)


            check = single_check("gbm", side, cost_rate, CHANGE_OF_THE_GAP, costly.gap - free.gap, known_change)
            checks.append({**check, "leland_ratio": ratio, "leland_ratio_error": error})

    heston = runs.loc[("heston", "buy", 0.0)]


    checks.append(single_check("heston", "buy", 0.0, GAP, heston.gap, heston.reference_gap))
    checks.append(single_check("heston", "buy", 0.0, IMPLIED_VOLATILITY, heston.mean_implied_volatility, heston.reference_volatility))

    return checks


def check_table(worlds):
    rows = []

    for check in known_answer_checks(worlds):
        measured = check.pop("measured")
        known = check.pop("known")

        difference, error = mean_and_error((measured - known).values)
        rows.append({**check, "mean_measured": np.mean(measured.values), "mean_known": np.mean(known.values), "difference": difference, "standard_error": error})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    worlds = run_worlds()
    worlds.to_csv(RESULTS / VALIDATION_FILE, index=False)
    
    print(check_table(worlds).to_string(index=False, float_format="{:.5f}".format, na_rep=""))
    path_premium = worlds.groupby(["world", "side", "cost_rate"], sort=False).path_premium.mean()
    print(path_premium.to_string(float_format="{:.5f}".format))

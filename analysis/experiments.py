import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import islice

import numpy as np
import pandas as pd

from analysis.stylized_facts import ACF_LAGS, absolute_to_deviation, excess_kurtosis, leverage_effect, return_moments
from config import RESULTS, Config, baseline
from model.simulation import simulate, summarise

REPLICATIONS_FILE = "replications.csv"
PATHS_FOLDER = "paths"
SAVED_PATHS = ("base", "no_impact", "write", "daily")
SEED = 20261213
WORLDS = 300
CONFIGURATIONS = {
    "base": {},
    "no_impact": {"hedging_pressure": 0.0},
    "write": {"end_user_side": "write"},
    "write_no_impact": {"end_user_side": "write", "hedging_pressure": 0.0},
    "daily": {"issue_every": 1},
    "daily_no_impact": {"issue_every": 1, "hedging_pressure": 0.0},
    "users_10": {"end_users": 10},
    "users_21": {"end_users": 21},
    "users_63": {"end_users": 63},
    "users_84": {"end_users": 84},
    "cost_0": {"cost_rate": 0.0},
    "cost_5": {"cost_rate": 0.0005},
    "cost_10": {"cost_rate": 0.001},
    "cost_20": {"cost_rate": 0.002},
    "cost_0_no_impact": {"cost_rate": 0.0, "hedging_pressure": 0.0},
    "cost_5_no_impact": {"cost_rate": 0.0005, "hedging_pressure": 0.0},
    "cost_10_no_impact": {"cost_rate": 0.001, "hedging_pressure": 0.0},
    "cost_20_no_impact": {"cost_rate": 0.002, "hedging_pressure": 0.0},
    "placebo": {"hedging_pressure": 0.0},
    "write_cost_0_no_impact": {"end_user_side": "write", "cost_rate": 0.0, "hedging_pressure": 0.0},
    "write_cost_5_no_impact": {"end_user_side": "write", "cost_rate": 0.0005, "hedging_pressure": 0.0},
    "write_cost_10_no_impact": {"end_user_side": "write", "cost_rate": 0.001, "hedging_pressure": 0.0},
    "write_cost_20_no_impact": {"end_user_side": "write", "cost_rate": 0.002, "hedging_pressure": 0.0},
}


END_USERS_ON = ["users_10", "users_21", "base", "users_63", "users_84"]
COSTS_ON = ["cost_0", "base", "cost_5", "cost_10", "cost_20"]
COSTS_OFF = ["cost_0_no_impact", "no_impact", "cost_5_no_impact", "cost_10_no_impact", "cost_20_no_impact"]


WRITE_COSTS_OFF = ["write_cost_0_no_impact", "write_no_impact", "write_cost_5_no_impact", "write_cost_10_no_impact", "write_cost_20_no_impact"]


END_USERS = [replace(Config(), **CONFIGURATIONS[name]).end_users for name in END_USERS_ON]
COST_BASIS_POINTS = [round(10_000 * replace(Config(), **CONFIGURATIONS[name]).cost_rate) for name in COSTS_ON]


def configuration(name):
    return replace(baseline(), **CONFIGURATIONS[name])


def simulate_world(name, config, world, worlds):
    amplification = None


    if name == "placebo":
        base_log = simulate(configuration("base"), [SEED, (world + 1) % worlds])
        amplification = base_log.feedback_ratio.to_numpy()


    return simulate(config, [SEED, world], amplification=amplification)


def row_statistics(log, config):
    returns = log.log_return.to_numpy()[config.burn_in:]


    return {
        **summarise(log, config),
        **return_moments(100 * returns),
        "excess_kurtosis": excess_kurtosis(returns),
        "absolute_to_deviation": absolute_to_deviation(returns),
        "absolute_to_deviation_monthly": absolute_to_deviation(returns, config.option_days),
        "leverage_effect": leverage_effect(returns),
    }


def statistic_names(config):


    return [
        "gap", "issues", "mean_implied_volatility", "mean_realised_volatility", "realised_volatility",
        "leland_number", "dealer_edge", "path_premium", "mean_feedback_ratio", "max_feedback_ratio",
        "max_feedback_bound", "multiple_root_share", "realised_variance", "predicted_amplification",
        *[f"cycle_variance_{day}" for day in range(config.option_days)],
        "mean_abs", "ac1", "hill", *[f"acf_{lag}" for lag in ACF_LAGS],
        "excess_kurtosis", "absolute_to_deviation", "absolute_to_deviation_monthly", "leverage_effect",
    ]


def run_replication(name, world, worlds=WORLDS):
    config = configuration(name)

    try:
        log = simulate_world(name, config, world, worlds)
    except RuntimeError:
        statistics, failed = dict.fromkeys(statistic_names(config), np.nan), True
    else:
        statistics = row_statistics(log, config)
        failed = not all(np.isfinite(value) for value in statistics.values())



    return {"configuration": name, "world": world, "failed": failed, **statistics}


def collect_rows(runs, names, worlds):
    started = time.perf_counter()
    rows = []


    for name in names:
        finished = list(islice(runs, worlds))
        failed = sum(row["failed"] for row in finished)
        elapsed = time.perf_counter() - started


        print(f"{name}: {len(finished)} runs, {failed} failed, {elapsed:.0f} s", flush=True)
        rows.extend(finished)

    return rows


def run_configurations(names, worlds, processes):
    run_names = [name for name in names for _ in range(worlds)]
    run_worlds = list(range(worlds)) * len(names)
    world_counts = [worlds] * len(run_names)

    if processes == 1:
        return collect_rows(map(run_replication, run_names, run_worlds, world_counts), names, worlds)

    with ProcessPoolExecutor(processes) as pool:
        return collect_rows(pool.map(run_replication, run_names, run_worlds, world_counts), names, worlds)


def save_paths(table, worlds):
    folder = RESULTS / PATHS_FOLDER
    folder.mkdir(parents=True, exist_ok=True)

    world_zero_failed = table[table.world == 0].set_index("configuration").failed


    for name in SAVED_PATHS:
        if world_zero_failed[name]:
            print(f"{name}: world 0 failed, no path saved", flush=True)
            continue

        log = simulate_world(name, configuration(name), 0, worlds)
        log.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")


def run_all(worlds=WORLDS, processes=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(run_configurations(list(CONFIGURATIONS), worlds, processes))
    table.to_csv(RESULTS / REPLICATIONS_FILE, index=False)
    save_paths(table, worlds)

    
    return table


if __name__ == "__main__":
    run_all()

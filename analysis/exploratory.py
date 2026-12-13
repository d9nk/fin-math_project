import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from analysis.experiments import SEED, WORLDS, configuration
from analysis.statistics import contrast, ratio_minus_one, within_worlds
from config import RESULTS
from model.simulation import analysed_auction_days, issue_variances, simulate, summarise

EXPLORATORY_FILE = "exploratory.json"
IMPACT_ON, IMPACT_OFF = "base", "no_impact"
GAP_MEASURES = ["gap", "exposure_weighted_gap", "path_premium"]
AMPLIFICATION_MEASURES = ["return_variance", "order_variance", "weighted_amplification"]
NO_LEARNING = 10 ** 9


def exposure_weighted_gap(log, config):
    implied, realised = issue_variances(log, config)
    expiry_rows = analysed_auction_days(config) + config.option_days - 1
    exposure = log.expired_exposure.to_numpy()[expiry_rows]


    return float((exposure * implied).sum() / (exposure * realised).sum() - 1)


def gap_measures(log, config):
    summary = summarise(log, config)


    return {
        "gap": summary["gap"],
        "exposure_weighted_gap": exposure_weighted_gap(log, config),
        "path_premium": summary["path_premium"],
    }


def amplification_measures(log, config):
    after = log.iloc[config.burn_in:]
    orders = after.net_order.to_numpy()
    ratios = after.feedback_ratio.to_numpy()
    valid = ratios < 1
    amplification = 1 / (1 - ratios[valid]) ** 2
    valid_orders = orders[valid]

    return {
        "return_variance": float(np.mean(after.log_return.to_numpy() ** 2)),
        "order_variance": float(np.mean((orders / config.depth) ** 2)),
        "weighted_amplification": float(np.sum(valid_orders ** 2 * amplification) / np.sum(valid_orders ** 2)),
    }


def world_measures(name, world):
    config = configuration(name)
    try:
        log = simulate(config, [SEED, world])
    except RuntimeError:
        return {"configuration": name, "world": world, **dict.fromkeys(GAP_MEASURES + AMPLIFICATION_MEASURES, np.nan)}

    return {"configuration": name, "world": world, **gap_measures(log, config), **amplification_measures(log, config)}


def measure_table():
    names = [IMPACT_ON] * WORLDS + [IMPACT_OFF] * WORLDS

    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(world_measures, names, list(range(WORLDS)) * 2))
    return pd.DataFrame(rows)


def gap_without_learning(name, world):
    config = replace(configuration(name), prior_issues=NO_LEARNING)

    try:
        log = simulate(config, [SEED, world])
    except RuntimeError:
        return np.nan

    return summarise(log, config)["gap"]


def footprint_without_learning():
    names = [IMPACT_ON] * WORLDS + [IMPACT_OFF] * WORLDS

    with ProcessPoolExecutor() as pool:
        gaps = np.reshape(list(pool.map(gap_without_learning, names, list(range(WORLDS)) * 2)), (2, WORLDS))

    return within_worlds(contrast, *(pd.Series(row) for row in gaps))


def amplification_summary(impact_on, impact_off):
    return {
        "realised": ratio_minus_one(impact_on.return_variance / impact_off.return_variance),
        "orders": ratio_minus_one(impact_on.order_variance / impact_off.order_variance),
        "within_run": ratio_minus_one(impact_on.return_variance / impact_on.order_variance),
        "order_weighted": ratio_minus_one(impact_on.weighted_amplification),
    }


def summarise_measures(table):
    impact_on = table[table.configuration == IMPACT_ON].set_index("world")
    impact_off = table[table.configuration == IMPACT_OFF].set_index("world")
    complete = impact_on.notna().all(axis=1) & impact_off.notna().all(axis=1)

    return {
        "worlds": len(complete),
        "failed_worlds": int((~complete).sum()),
        "impact_on": {name: float(impact_on[name][complete].mean()) for name in GAP_MEASURES},
        "impact_off": {name: float(impact_off[name][complete].mean()) for name in GAP_MEASURES},
        "footprints": {name: contrast(impact_on[name][complete], impact_off[name][complete])
                       for name in GAP_MEASURES},
        "amplification": amplification_summary(impact_on[complete], impact_off[complete]),
    }


def run_exploratory():
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {**summarise_measures(measure_table()), "no_learning": footprint_without_learning()}
    (RESULTS / EXPLORATORY_FILE).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    return summary


if __name__ == "__main__":
    summary = run_exploratory()
    
    for name, result in {**summary["footprints"], **summary["amplification"], "no_learning": summary["no_learning"]}.items():
        print(f"{name}: {result['mean']:+.4f} ({result['ci_low']:+.4f}, {result['ci_high']:+.4f})")

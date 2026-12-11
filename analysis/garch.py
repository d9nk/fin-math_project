import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analysis.experiments import SEED, WORLDS, configuration
from analysis.statistics import complete_worlds, footprint, with_verdict
from analysis.stylized_facts import load_returns
from config import RESULTS
from model.garch import garch_variances
from model.simulation import simulate, summarise

GARCH_FILE = "garch.json"
IMPACT_ON, IMPACT_OFF = "base", "no_impact"
START = (0.1, 0.8)


def negative_log_likelihood(parameters, returns):
    alpha, beta = parameters

    if min(alpha, beta) < 0 or alpha + beta >= 1:
        return np.inf

    variances = garch_variances(returns, alpha, beta)[:-1]

    return float(0.5 * np.sum(np.log(variances) + returns ** 2 / variances))


def fit_garch(returns):
    returns = np.asarray(returns, dtype=float)
    result = minimize(negative_log_likelihood, START, args=(returns,), method="Nelder-Mead")

    if not result.success:
        raise RuntimeError(f"the likelihood of the GARCH model was not maximised: {result.message}")

    alpha, beta = (float(value) for value in result.x)

    return {"alpha": alpha, "beta": beta}


def garch_configuration(name, estimates):
    return replace(configuration(name), dealer_forecast="garch",
                   garch_alpha=estimates["alpha"], garch_beta=estimates["beta"])


def world_gap(name, world, estimates):
    config = garch_configuration(name, estimates)

    try:
        log = simulate(config, [SEED, world])
    except RuntimeError:
        return np.nan

    return summarise(log, config)["gap"]


def gap_table(estimates, worlds=WORLDS):
    names = [IMPACT_ON] * worlds + [IMPACT_OFF] * worlds
    numbers = list(range(worlds)) * 2

    with ProcessPoolExecutor() as pool:
        gaps = list(pool.map(world_gap, names, numbers, [estimates] * len(names)))

    table = pd.DataFrame({"configuration": names, "world": numbers, "gap": gaps})

    return table.pivot(index="world", columns="configuration", values="gap")


def run_garch(worlds=WORLDS):
    estimates = fit_garch(load_returns().to_numpy())
    gaps = gap_table(estimates, worlds)

    (impact_on, impact_off), failed_worlds = complete_worlds(gaps[IMPACT_ON], gaps[IMPACT_OFF])

    result = {
        "estimates": estimates,
        "gap_impact_on": float(impact_on.mean()),
        "gap_impact_off": float(impact_off.mean()),
        "footprint": {**with_verdict(footprint(impact_on, impact_off)), "failed_worlds": failed_worlds},
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / GARCH_FILE).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    return result


if __name__ == "__main__":
    result = run_garch()
    estimates, effect = result["estimates"], result["footprint"]

    print(f"alpha {estimates['alpha']:.4f}, beta {estimates['beta']:.4f}")
    print(f"footprint with GARCH dealers: {effect['mean']:+.4f} ({effect['ci_low']:+.4f}, {effect['ci_high']:+.4f})")

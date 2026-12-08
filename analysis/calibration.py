import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analysis.stylized_facts import load_returns, return_moments
from config import CALIBRATION_FILE, RESULTS, Config
from model.simulation import simulate

SEED = 20261121
RUNS = 8
SAMPLE_DAYS = 6000
RESAMPLES = 1000
BLOCK_MOMENTS = {
    250: ("mean_abs", "ac1", "hill", "acf_1", "acf_5"),
    750: ("acf_10", "acf_25", "acf_50", "acf_100"),
}
GRID_PARAMETERS = ("fundamentalist_noise", "chartist_noise")
COARSE_HALF_WIDTH = 0.5
COARSE_POINTS = 9
FINE_HALF_WIDTH = 0.125
FINE_POINTS = 7
GRID_MOVES = 3
IGNORED_MOMENT = "ac1"
TOLERANCE_IN_ERRORS = 2
MOMENTS_ALLOWED_OFF = 2
NELDER_MEAD_OPTIONS = {"xatol": 0.005, "fatol": 0.01, "maxfev": 300}


def block_resample(returns, block_days, sample_days, rng):
    starts = rng.integers(0, len(returns) - block_days + 1, sample_days // block_days)


    return np.concatenate([returns[start:start + block_days] for start in starts])


def moment_errors(returns, resamples=RESAMPLES, seed=0):
    returns = np.asarray(returns, dtype=float)

    rng = np.random.default_rng(seed)
    longest_block = max(BLOCK_MOMENTS)

    sample_days = min(SAMPLE_DAYS, len(returns) // longest_block * longest_block)

    errors = {}

    for block_days, names in BLOCK_MOMENTS.items():
        samples = [return_moments(block_resample(returns, block_days, sample_days, rng))
                   for _ in range(resamples)]
        

        for name in names:
            errors[name] = float(np.std([moments[name] for moments in samples], ddof=1))


    return errors


def distance(simulated, empirical, errors):
    return float(sum((simulated[name] - empirical[name]) ** 2 / errors[name] ** 2 for name in empirical))


def moments_off(simulated, empirical, errors):
    return [name for name in empirical if name != IGNORED_MOMENT and abs(simulated[name] - empirical[name]) > TOLERANCE_IN_ERRORS * errors[name]]


def grid(centre, half_width, points):
    factors = np.linspace(1 - half_width, 1 + half_width, points)

    return [(float(centre[0] * first), float(centre[1] * second)) for first in factors for second in factors]


def run_moments(parameters, run, days):
    defaults = Config()
    config = replace(defaults, steps=defaults.burn_in + days, **parameters)


    try:
        log = simulate(config, [SEED, run])
    except RuntimeError:
        return None

    return return_moments(100 * log.log_return.values[config.burn_in:])


def run_candidates(candidates, runs, days):
    repeated_candidates = [candidate for candidate in candidates for _ in range(runs)]
    run_numbers = list(range(runs)) * len(candidates)


    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run_moments, repeated_candidates, run_numbers, [days] * len(repeated_candidates)))
    return [results[first:first + runs] for first in range(0, len(results), runs)]


def mean_moments(results):
    return {name: float(np.mean([moments[name] for moments in results])) for name in results[0]}


def simulated_moments(fundamentalist_noise, chartist_noise, runs, days, **parameters):
    candidate = {"fundamentalist_noise": fundamentalist_noise, "chartist_noise": chartist_noise, **parameters}
    results = run_candidates([candidate], runs, days)[0]


    if None in results:
        raise RuntimeError(f"{results.count(None)} of {runs} runs failed at {candidate}")
    

    return mean_moments(results)


def point_distance(results, empirical, errors):
    if None in results:
        return np.inf
    
    fit = distance(mean_moments(results), empirical, errors)


    return fit if np.isfinite(fit) else np.inf


def grid_row(parameters, results, empirical, errors):
    fit = point_distance(results, empirical, errors)


    return {**parameters, "distance": fit if np.isfinite(fit) else None, "failed_runs": results.count(None)}


def search_grid(centre, half_width, points, empirical, errors, runs, days):


    candidates = [dict(zip(GRID_PARAMETERS, pair)) for pair in grid(centre, half_width, points)]


    rows = [grid_row(candidate, results, empirical, errors)
            for candidate, results in zip(candidates, run_candidates(candidates, runs, days))]
    
    return {"centre": list(centre), "half_width": half_width, "points": points, "distances": rows}


def best_point(grid_result):
    usable = [row for row in grid_result["distances"] if row["distance"] is not None]


    if not usable:
        raise RuntimeError(f"every point of the grid centred on {grid_result['centre']} failed")
    

    best = min(usable, key=lambda row: row["distance"])

    return tuple(best[name] for name in GRID_PARAMETERS)


def best_on_edge(grid_result):
    for value, name in zip(best_point(grid_result), GRID_PARAMETERS):
        values = [row[name] for row in grid_result["distances"]]


        if value in (min(values), max(values)):
            return True
        
    return False


def coarse_search(centre, empirical, errors, runs, days):
    grids = [search_grid(centre, COARSE_HALF_WIDTH, COARSE_POINTS, empirical, errors, runs, days)]


    for _ in range(GRID_MOVES):
        if not best_on_edge(grids[-1]):
            break


        centre = best_point(grids[-1])
        grids.append(search_grid(centre, COARSE_HALF_WIDTH, COARSE_POINTS, empirical, errors, runs, days))

    return grids


def scaled(start, scale):
    return {name: float(start[name] * factor) for name, factor in zip(start, scale)}


def scaled_distance(scale, start, empirical, errors, runs, days, failed_counts):
    parameters = scaled(start, scale)


    if min(parameters.values()) <= 0:
        return np.inf

    results = run_candidates([parameters], runs, days)[0]
    failed_counts.append(results.count(None))

    return point_distance(results, empirical, errors)


def four_parameter_search(start, grid_distance, empirical, errors, runs, days):
    failed_counts = []
    result = minimize(scaled_distance, np.ones(len(start)), method="Nelder-Mead", options=NELDER_MEAD_OPTIONS, args=(start, empirical, errors, runs, days, failed_counts))

    if result.fun < grid_distance:
        estimates = scaled(start, result.x)
    else:
        estimates = {name: start[name] for name in GRID_PARAMETERS}

    nelder_mead = {"start": start, "evaluations": result.nfev, "converged": result.success, "distance_before": grid_distance, "distance_after": float(result.fun), "failed_runs": sum(failed_counts)}


    return estimates, nelder_mead


def calibrate():
    returns = 100 * load_returns().to_numpy()
    days = len(returns)
    empirical = return_moments(returns)
    errors = moment_errors(returns)

    defaults = Config()
    centre = (defaults.fundamentalist_noise, defaults.chartist_noise)
    grids = coarse_search(centre, empirical, errors, RUNS, days)
    edge_rule_exhausted = best_on_edge(grids[-1])

    fine = search_grid(best_point(grids[-1]), FINE_HALF_WIDTH, FINE_POINTS, empirical, errors, RUNS, days)
    grids.append(fine)

    estimates = dict(zip(GRID_PARAMETERS, best_point(fine)))
    simulated = simulated_moments(**estimates, runs=RUNS, days=days)

    grid_optimum = {**estimates, "distance": distance(simulated, empirical, errors), "moments_off": moments_off(simulated, empirical, errors)}

    nelder_mead = None


    if len(grid_optimum["moments_off"]) > MOMENTS_ALLOWED_OFF:

        start = {**estimates, "herding": defaults.herding, "misalignment": defaults.misalignment}
        estimates, nelder_mead = four_parameter_search(start, grid_optimum["distance"], empirical, errors, RUNS, days)

    
        simulated = simulated_moments(**estimates, runs=RUNS, days=days)

    result = {
        "estimates": estimates,
        "estimated_parameters": list(estimates),
        "empirical": empirical,
        "simulated": simulated,
        "standard_errors": errors,
        "distance": distance(simulated, empirical, errors),
        "moments_off": moments_off(simulated, empirical, errors),
        "grids": grids,
        "edge_rule_exhausted": edge_rule_exhausted,
        "grid_optimum": grid_optimum,
        "nelder_mead": nelder_mead,
        "runs": RUNS,
        "days": days,
        "burn_in": defaults.burn_in,
    }


    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / CALIBRATION_FILE).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    return result


if __name__ == "__main__":
    result = calibrate()


    table = pd.DataFrame({key: result[key] for key in ("empirical", "standard_errors", "simulated")})
    table["difference_in_errors"] = (table.simulated - table.empirical) / table.standard_errors

    
    print(table.to_string(float_format="{:.4f}".format))
    print(result["estimates"], result["distance"])

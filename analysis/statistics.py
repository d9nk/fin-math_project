import json
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from analysis.experiments import (COST_BASIS_POINTS, COSTS_OFF, COSTS_ON, END_USERS, END_USERS_ON, REPLICATIONS_FILE,
                                  WRITE_COSTS_OFF)
from analysis.prediction import PREDICTION_FILE
from analysis.stylized_facts import SUMMARY_FILE
from config import RESULTS, Config

TESTS_FILE = "tests.json"
ALPHA = 0.05
SMALLEST_EFFECT = 0.005
BOOTSTRAP_RESAMPLES = 10_000
EFFECT_SIZES = {"h1": "mean_difference", "h2": "hodges_lehmann", "h3": "beta"}
SUMMARY_COLUMNS = ["ci_low", "ci_high", "statistic", "p_value", "holm_p_value", "rejected", "n", "failed_worlds", "verdict"]


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)


    not_yet_rejected = len(p_values) - np.arange(len(p_values))
    stepped = np.maximum.accumulate(not_yet_rejected * p_values[order])

    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(stepped, 1.0)

    return adjusted.tolist()


def world_bootstrap(statistic, *samples, resamples=BOOTSTRAP_RESAMPLES, seed=0):
    samples = [np.asarray(sample, dtype=float) for sample in samples]


    worlds = len(samples[0])
    rng = np.random.default_rng(seed)

    values = np.empty(resamples)

    for resample in range(resamples):
        drawn = rng.integers(0, worlds, worlds)
        values[resample] = statistic(*[sample[drawn] for sample in samples])

    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_differences(treatment, control):
    return np.asarray(treatment, dtype=float) - np.asarray(control, dtype=float)


def standard_error(values):
    return values.std(ddof=1) / np.sqrt(len(values))


def t_interval(values):
    margin = stats.t.ppf(0.975, len(values) - 1) * standard_error(values)


    return float(values.mean() - margin), float(values.mean() + margin)


def mean_and_interval(values):
    ci_low, ci_high = t_interval(values)

    return {"mean": float(values.mean()), "ci_low": ci_low, "ci_high": ci_high}


def contrast(treatment, control):
    differences = paired_differences(treatment, control)

    return {**mean_and_interval(differences), "n": len(differences)}


def ratio_minus_one(ratios):
    excess = np.asarray(ratios, dtype=float) - 1


    return {**mean_and_interval(excess), "n": len(excess)}


def paired_t_test(treatment, control):
    differences = paired_differences(treatment, control)
    test = stats.ttest_rel(treatment, control, alternative="greater")

    ci_low, ci_high = t_interval(differences)
    bootstrap_low, bootstrap_high = world_bootstrap(np.mean, differences)

    return {
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "degrees_of_freedom": len(differences) - 1,
        "mean_difference": float(differences.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "standardised": float(differences.mean() / differences.std(ddof=1)),
        "positive_share": float(np.mean(differences > 0)),
        "shapiro_p": float(stats.shapiro(differences).pvalue),
        "wilcoxon_p": float(stats.wilcoxon(differences, alternative="greater").pvalue),
        "bootstrap_low": bootstrap_low,
        "bootstrap_high": bootstrap_high,
        "n": len(differences),
    }


def hodges_lehmann(differences):
    first, second = np.triu_indices(len(differences))
    walsh_averages = (differences[first] + differences[second]) / 2


    return float(np.median(walsh_averages))


def signed_rank_test(treatment, control):
    differences = paired_differences(treatment, control)
    test = stats.wilcoxon(differences, alternative="less")
    ci_low, ci_high = world_bootstrap(hodges_lehmann, differences)

    negative = int(np.sum(differences < 0))
    sign_test = stats.binomtest(negative, np.count_nonzero(differences), 0.5, alternative="greater")

    return {
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "hodges_lehmann": hodges_lehmann(differences),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "negative_share": negative / len(differences),
        "skewness": float(stats.skew(differences)),
        "sign_test_p": float(sign_test.pvalue),
        "paired_t_p": float(stats.ttest_rel(treatment, control, alternative="less").pvalue),
        "n": len(differences),
    }


def ratio_of_means(numerator, denominator):


    return float(numerator.mean() / denominator.mean())


def interaction_test(single_on, single_off, daily_on, daily_off):
    footprint_single = paired_differences(single_on, single_off)
    footprint_daily = paired_differences(daily_on, daily_off)
    double = footprint_single - footprint_daily

    clustered_error = standard_error(double)
    statistic = double.mean() / clustered_error

    ci_low, ci_high = t_interval(double)
    bootstrap_low, bootstrap_high = world_bootstrap(np.mean, double)
    ratio_low, ratio_high = world_bootstrap(ratio_of_means, footprint_daily, footprint_single)

    return {
        "beta": float(double.mean()),
        "standard_error": float(clustered_error),
        "statistic": float(statistic),
        "p_value": float(stats.t.sf(statistic, len(double) - 1)),
        "degrees_of_freedom": len(double) - 1,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "shapiro_p": float(stats.shapiro(double).pvalue),
        "bootstrap_low": bootstrap_low,
        "bootstrap_high": bootstrap_high,
        "footprint_single": float(footprint_single.mean()),
        "footprint_daily": float(footprint_daily.mean()),
        "ratio": ratio_of_means(footprint_daily, footprint_single),
        "ratio_ci_low": ratio_low,
        "ratio_ci_high": ratio_high,
        "n": len(double),
    }


def leland_slope(gaps, leland_numbers):
    gaps = np.asarray(gaps, dtype=float)
    leland_numbers = np.asarray(leland_numbers, dtype=float)

    changes = gaps - gaps[:, :1]
    slopes = np.sum(leland_numbers * changes, axis=1) / np.sum(leland_numbers ** 2, axis=1)
    ci_low, ci_high = t_interval(slopes)

    return {"slope": float(slopes.mean()), "ci_low": ci_low, "ci_high": ci_high, "n": len(slopes)}


def world_table(replications, column):
    runs = replications.assign(value=replications[column].where(~replications["failed"]))


    return runs.pivot(index="world", columns="configuration", values="value").sort_index()


def complete_worlds(*samples):
    finite = np.isfinite(pd.concat(samples, axis=1)).all(axis=1)
    return [sample[finite].to_numpy() for sample in samples], int((~finite).sum())


def within_worlds(analysis, *samples):
    complete, failed_worlds = complete_worlds(*samples)


    return {**analysis(*complete), "failed_worlds": failed_worlds}


def footprint(impact_on, impact_off):
    low, high = world_bootstrap(np.mean, paired_differences(impact_on, impact_off))


    return {**contrast(impact_on, impact_off), "bootstrap_low": low, "bootstrap_high": high}


def sensitivity(table, on_names, off_names, levels):
    rows = []


    for level, on_name, off_name in zip(levels, on_names, off_names, strict=True):
        row = within_worlds(footprint, table[on_name], table[off_name])
        rows.append({"level": level, **row, "above_zero": row["ci_low"] > 0})

    return rows


def verdict(ci_low, ci_high):
    if ci_low > SMALLEST_EFFECT:
        return "above"
    if ci_high < -SMALLEST_EFFECT:
        return "below"
    if -SMALLEST_EFFECT < ci_low and ci_high < SMALLEST_EFFECT:
        return "negligible"
    

    return "inconclusive"


def with_verdict(result):
    return {**result, "verdict": verdict(result["ci_low"], result["ci_high"])}


def with_decision(test, holm_p_value):
    decision = {"holm_p_value": holm_p_value, "alpha": ALPHA, "rejected": holm_p_value < ALPHA}
    return with_verdict({**test, **decision})


def registered_tests(gaps):
    tests = [
        within_worlds(paired_t_test, gaps["base"], gaps["no_impact"]),
        within_worlds(signed_rank_test, gaps["write"], gaps["write_no_impact"]),
        within_worlds(interaction_test, gaps["base"], gaps["no_impact"], gaps["daily"], gaps["daily_no_impact"]),
    ]

    holm_p_values = holm([test["p_value"] for test in tests])
    return [with_decision(test, holm_p_value) for test, holm_p_value in zip(tests, holm_p_values)]


def predicted_by_trade_vol(prediction, column, live_issues, end_users):
    rows = prediction[(prediction["live_issues"] == live_issues) & (prediction["end_users"] == end_users)]
    rows = rows.set_index("trade_vol").loc[["trailing", "vix"]]
    return rows[column].where(rows["issues_dropped"] == 0)


def none_if_missing(value):
    return None if np.isnan(value) else float(value)


def predicted_range(sizes, name="predicted"):
    low, high = sizes.min(skipna=False), sizes.max(skipna=False)
    return {f"{name}_low": none_if_missing(low), f"{name}_high": none_if_missing(high)}


def registered_predictions(prediction):
    defaults = Config()
    end_users = defaults.end_users
    daily_issues = replace(defaults, issue_every=1).live_issues

    single = predicted_by_trade_vol(prediction, "short_gamma", live_issues=1, end_users=end_users)
    daily = predicted_by_trade_vol(prediction, "short_gamma", live_issues=daily_issues, end_users=end_users)
    written = predicted_by_trade_vol(prediction, "long_gamma", live_issues=1, end_users=end_users)

    return {
        "h1": predicted_range(single),
        "h2": predicted_range(written),
        "h3": {**predicted_range(single - daily), **predicted_range(daily / single, "predicted_ratio"),
               **predicted_range(daily, "predicted_daily")},
    }


def ratio_or_none(value, size):
    return None if size is None else value / size


def ratios_to_predicted(estimate, predicted):

    return {
        "ratio_to_predicted_low": ratio_or_none(estimate, predicted["predicted_low"]),
        "ratio_to_predicted_high": ratio_or_none(estimate, predicted["predicted_high"]),
    }


def predicted_sizes(prediction, end_users):
    short_gamma = predicted_by_trade_vol(prediction, "short_gamma", live_issues=1, end_users=end_users)


    return {"predicted_trailing": none_if_missing(short_gamma["trailing"]), "predicted_vix": none_if_missing(short_gamma["vix"])}


def market_size_sensitivity(gaps, prediction):
    rows = sensitivity(gaps, END_USERS_ON, ["no_impact"] * len(END_USERS), END_USERS)


    return [{**row, **predicted_sizes(prediction, row["level"])} for row in rows]


def amplification(variance_on, variance_off, predicted):
    return {**ratio_minus_one(variance_on / variance_off), "predicted": float(predicted.mean() - 1)}


def decomposition(costless, no_impact, base):
    return {
        "break_even": mean_and_interval(costless),
        "cost_of_hedging": mean_and_interval(paired_differences(no_impact, costless)),
        "footprint": mean_and_interval(paired_differences(base, no_impact)),
        "total": float(base.mean()),
        "n": len(base),
    }


def failed_runs(replications):
    counts = replications.groupby("configuration", sort=False)["failed"].sum()


    return {name: int(count) for name, count in counts.items()}


def run_tests(results=RESULTS):
    replications = pd.read_csv(results / REPLICATIONS_FILE)
    prediction = pd.read_csv(results / PREDICTION_FILE)
    data = json.loads((results / SUMMARY_FILE).read_text())

    gaps = world_table(replications, "gap")
    path_premiums = world_table(replications, "path_premium")
    variances = world_table(replications, "realised_variance")
    amplifications = world_table(replications, "predicted_amplification")
    leland_numbers = world_table(replications, "leland_number")

    h1, h2, h3 = registered_tests(gaps)
    predicted = registered_predictions(prediction)
    h1_ratios = ratios_to_predicted(h1["mean_difference"], predicted["h1"])
    h2_ratios = ratios_to_predicted(h2["hodges_lehmann"], predicted["h2"])
    share_of_data_gap = h1["mean_difference"] / data["relative_gap"]

    path_statistic = within_worlds(contrast, path_premiums["base"], path_premiums["no_impact"])
    bars = within_worlds(decomposition, gaps["cost_0_no_impact"], gaps["no_impact"], gaps["base"])

    tests = {
        "smallest_effect_of_interest": SMALLEST_EFFECT,
        "h1": {**h1, **predicted["h1"], **h1_ratios, "share_of_data_gap": share_of_data_gap},
        "h2": {**h2, **predicted["h2"], **h2_ratios},
        "h3": {**h3, **predicted["h3"]},
        "sensitivity_market_size": market_size_sensitivity(gaps, prediction),
        "sensitivity_costs": sensitivity(gaps, COSTS_ON, COSTS_OFF, COST_BASIS_POINTS),
        "placebo": with_verdict(within_worlds(contrast, gaps["placebo"], gaps["no_impact"])),
        "path_statistic": {**path_statistic, "footprint": h1["mean_difference"]},
        "amplification": within_worlds(amplification, variances["base"], variances["no_impact"],
                                       amplifications["base"]),
        "leland": within_worlds(leland_slope, gaps[COSTS_OFF], leland_numbers[COSTS_OFF]),
        "leland_write": within_worlds(leland_slope, gaps[WRITE_COSTS_OFF], leland_numbers[WRITE_COSTS_OFF]),
        "decomposition": {
            **bars,
            "relative_gap": data["relative_gap"],
            "relative_gap_non_overlapping": data["relative_gap_non_overlapping"],
        },
        "failed_runs": failed_runs(replications),
    }


    results.mkdir(parents=True, exist_ok=True)
    (results / TESTS_FILE).write_text(json.dumps(tests, indent=2, allow_nan=False) + "\n")

    return tests


def summary_table(tests):
    rows = []

    
    for name, effect_size in EFFECT_SIZES.items():
        test = tests[name]
        columns = {key: test[key] for key in SUMMARY_COLUMNS}
        rows.append({"test": name, "estimate": test[effect_size], **columns})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(summary_table(run_tests()).to_string(index=False, float_format="{:.4g}".format))

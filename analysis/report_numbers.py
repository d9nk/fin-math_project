import json
from dataclasses import replace
from math import floor, log10, pi, sqrt

import numpy as np
import pandas as pd
from scipy import stats

from analysis.calibration import (BLOCK_MOMENTS, COARSE_HALF_WIDTH, COARSE_POINTS, FINE_HALF_WIDTH, FINE_POINTS, GRID_MOVES, MOMENTS_ALLOWED_OFF, RESAMPLES, RUNS, SAMPLE_DAYS, TOLERANCE_IN_ERRORS)
from analysis.experiments import COST_BASIS_POINTS, END_USERS, REPLICATIONS_FILE
from analysis.exploratory import EXPLORATORY_FILE
from analysis.garch import GARCH_FILE
from analysis.prediction import PREDICTION_FILE
from analysis.statistics import (BOOTSTRAP_RESAMPLES, EFFECT_SIZES, TESTS_FILE, complete_worlds, mean_and_interval, world_table)
from analysis.stylized_facts import ACF_LAGS, HILL_TAIL, SUMMARY_FILE, load_returns
from analysis.validation import (CHANGE_OF_THE_GAP, COST_RATES, DEALERS_PROFIT, GAP, HESTON, IMPLIED_VOLATILITY, SIDE_NAMES, VALIDATION_FILE, VOLATILITY, WORLD_NAMES, known_answer_checks)
from config import CALIBRATION_FILE, RESULTS, ROOT, Config, baseline
from model.clearing import SEARCH_LIMIT, SEARCH_STEP
from model.option_book import INTEREST_RATE
from model.simulation import analysed_auction_days

GENERATED = ROOT / "report" / "generated"
PERCENTILES = (5, 95)
LEVEL_WORDS = {0: "Zero", 1: "One", 5: "Five", 10: "Ten", 20: "Twenty", 21: "TwentyOne", 42: "FortyTwo", 63: "SixtyThree", 84: "EightyFour"}

MOMENT_WORDS = {
    "mean_abs": ("the mean absolute return", "Mean absolute return"),
    "ac1": ("the autocorrelation of returns at lag 1", "Autocorrelation of $r$, lag 1"),
    "hill": ("the Hill index of the tail", "Hill index of the tail"),
    **{f"acf_{lag}": (f"the autocorrelation of absolute returns at lag {lag}", f"Autocorrelation of $|r|$, lag {lag}")
       for lag in ACF_LAGS},
}

SPECULATOR_PARAMETERS = {
    "price_impact": (r"$\mu$", "price impact"),
    "fundamentalist_strength": (r"$\phi$", "fundamentalist reaction"),
    "chartist_strength": (r"$\chi$", "chartist reaction"),
    "predisposition": (r"$\alpha_0$", "predisposition"),
    "choice_intensity": (r"$\lambda$", "intensity of choice"),
    "herding": (r"$\alpha_n$", "herding"),
    "misalignment": (r"$\alpha_p$", "misalignment"),
    "fundamentalist_noise": (r"$\sigma_f$", "fundamentalist noise"),
    "chartist_noise": (r"$\sigma_c$", "chartist noise"),
}


QUANTITIES = {
    GAP: ("gap", 100),
    DEALERS_PROFIT: (r"dealers' profit, $10^{-4}$", 10_000),
    CHANGE_OF_THE_GAP: ("change of the gap", 100),
    IMPLIED_VOLATILITY: (r"implied volatility, \%", 100),
}


FIGURE_SOURCES = {
    "vix_against_realised": ("data/sp500.csv", "data/vix.csv"),
    "validation_worlds": ("results/validation.csv",),
    "stylized_facts": ("data/sp500.csv", "results/paths/base.csv", "results/replications.csv"),
    "expiry_cycle": ("results/paths/base.csv", "results/paths/no_impact.csv", "results/replications.csv",
                     "results/tests.json", "results/exploratory.json"),
    "footprint_test": ("results/tests.json", "results/replications.csv"),
    "market_size_and_costs": ("results/tests.json",),
    "gap_decomposition": ("results/tests.json",),
    "calibration_surface": ("results/calibration.json",),
    "leland_pass_through": ("results/tests.json", "results/replications.csv"),
}


def number(value, decimals):
    if not np.isfinite(value):
        raise ValueError(f"cannot write the number {value}")
    text = f"{abs(value):,.{decimals}f}".replace(",", r"\,")
    return r"\ensuremath{-}" + text if round(value, decimals) < 0 else text


def integer(value):
    if value != round(value):
        raise ValueError(f"{value} is not a whole number")
    return number(value, 0)


def points(value):
    return number(100 * value, 2)


def basis_points(value):
    return number(10_000 * value, 2)


def significant(value, digits=3):
    if not np.isfinite(value):
        raise ValueError(f"cannot write the number {value}")
    if value == 0:
        return "0"
    rounded = float(f"{value:.{digits}g}")
    return number(rounded, max(digits - 1 - floor(log10(abs(rounded))), 0))


def as_written(value):
    decimals = len(np.format_float_positional(value, trim="-").partition(".")[2])
    return number(value, decimals)


def p_value(value):
    return r"\ensuremath{<}\,0.001" if value < 0.001 else significant(value)


def optional(formatter, value, *args):
    return "---" if value is None else formatter(value, *args)


def prediction(value):
    return optional(points, value)


def yes_no(flag):
    return "yes" if flag else "no"


def in_words(items):
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def bracket(low, high):
    return f"[{low}, {high}]"


def camel(key):
    return "".join(word.capitalize() for word in key.split("_"))


def world_mean(replications, column, name="base"):
    return world_table(replications, column)[name].mean()


def world_interval(replications, column, name):
    samples, _ = complete_worlds(world_table(replications, column)[name])
    return mean_and_interval(samples[0])


def data_numbers(data, first_year, last_year):
    return {
        "dataFirstYear": str(first_year),
        "dataLastYear": str(last_year),
        "dataMeanVix": number(100 * data["mean_vix"], 1),
        "dataRealisedVolatility": number(100 * data["mean_forward_realised_volatility"], 1),
        "dataShareVixAbove": number(100 * data["share_of_days_vix_above_realised"], 1),
        "dataGap": number(data["relative_gap"], 4),
        "dataGapPercent": points(data["relative_gap"]),
        "dataExcessKurtosis": number(data["excess_kurtosis"], 2),
        "dataAbsoluteToDeviation": number(data["mean_absolute_to_standard_deviation"], 3),
        "dataAbsoluteToDeviationMonthly": number(data["mean_absolute_to_standard_deviation_monthly"], 3),
    }


def config_numbers(config):
    daily = replace(config, issue_every=1)
    lowest_rule_share = min(config.committed_fundamentalists, config.committed_chartists) / config.speculators

    counts = {
        "Steps": config.steps, "BurnIn": config.burn_in, "MarketOpen": config.market_open,
        "DaysPerYear": config.days_per_year, "StartPrice": config.start_price,
        "CommittedFundamentalists": config.committed_fundamentalists,
        "CommittedChartists": config.committed_chartists, "Switchers": config.switchers,
        "EndUsers": config.end_users, "Dealers": config.dealers, "OptionDays": config.option_days,
        "LotsPerUser": config.lots_per_user, "WindowLow": config.window_low, "WindowHigh": config.window_high,
        "PriorIssues": config.prior_issues, "ReferenceOpenInterest": config.reference_open_interest,
        "AnalysedDays": config.steps - config.burn_in, "AnalysedIssues": len(analysed_auction_days(config)),
        "LastIssueDay": config.steps - config.option_days, "Speculators": config.speculators,
        "Agents": config.agents, "Depth": config.depth, "OpenInterest": config.open_interest,
        "LotsPerDealer": config.lots_per_dealer, "DailyRollingUsers": config.end_users // daily.live_issues,
        "DailyLotsPerIssue": daily.lots_per_issue,
    }

    shares = {
        "ShareCommittedFundamentalists": config.committed_fundamentalists,
        "ShareCommittedChartists": config.committed_chartists, "ShareSwitchers": config.switchers,
        "ShareEndUsers": config.end_users, "ShareDealers": config.dealers,
    }

    return {
        **{f"config{name}": integer(value) for name, value in counts.items()},
        **{f"config{name}": integer(round(100 * value / config.agents)) for name, value in shares.items()},
        "configTargetFeedback": as_written(config.target_feedback),
        "configReferenceVolatility": number(100 * config.reference_volatility, 1),
        "configLowestRuleShare": number(lowest_rule_share, 2),
        "configHighestRuleShare": number(1 - lowest_rule_share, 2),
        "configContractMultiplier": significant(config.contract_multiplier),
        "clearingSearchStep": as_written(SEARCH_STEP),
        "clearingSearchLimit": as_written(SEARCH_LIMIT),
    }


def prediction_numbers(prediction_table):
    baseline_rows = prediction_table[(prediction_table.live_issues == 1)
                                     & (prediction_table.end_users == Config().end_users)]
    return {
        "predictionMeanFeedbackLow": significant(baseline_rows.mean_ratio.min()),
        "predictionMeanFeedbackHigh": significant(baseline_rows.mean_ratio.max()),
        "predictionMaxFeedbackLow": significant(baseline_rows.max_ratio.min()),
        "predictionMaxFeedbackHigh": significant(baseline_rows.max_ratio.max()),
        "predictionVarianceAmplificationLow": points(baseline_rows.variance_amplification.min()),
        "predictionVarianceAmplificationHigh": points(baseline_rows.variance_amplification.max()),
    }


def comparison(check):
    label, scale = QUANTITIES[check["quantity"]]
    difference = mean_and_interval(np.asarray(check["measured"] - check["known"], dtype=float))
    return {**check, "label": label, "mean_measured": scale * float(np.mean(check["measured"])),
            "mean_known": scale * float(np.mean(check["known"])), "difference": scale * difference["mean"],
            "ci_low": scale * difference["ci_low"], "ci_high": scale * difference["ci_high"]}


def known_answer_comparisons(validation):
    return {(check["world"], check["side"], check["cost"], check["quantity"]): comparison(check)
            for check in known_answer_checks(validation)}


def validation_numbers(validation, checks):
    buy_gap = checks[("gbm", "buy", 0, GAP)]
    write_gap = checks[("gbm", "write", 0, GAP)]
    buy_profit = checks[("gbm", "buy", 0, DEALERS_PROFIT)]
    write_profit = checks[("gbm", "write", 0, DEALERS_PROFIT)]
    heston_gap = checks[("heston", "buy", 0, GAP)]
    heston_volatility = checks[("heston", "buy", 0, IMPLIED_VOLATILITY)]
    cost_checks = [check for check in checks.values() if check["quantity"] == CHANGE_OF_THE_GAP]

    numbers = {
        "validationReplications": integer(validation.replication.nunique()),
        "validationVolatility": number(100 * VOLATILITY, 1),
        "validationHestonKappa": as_written(HESTON["kappa"]),
        "validationHestonTheta": significant(HESTON["theta"]),
        "validationHestonXi": as_written(HESTON["xi"]),
        "validationHestonRho": as_written(HESTON["rho"]),
        "validationCostLow": integer(round(10_000 * COST_RATES[1])),
        "validationCostHigh": integer(round(10_000 * COST_RATES[-1])),
        "validationGbmBuyGapDifference": number(buy_gap["difference"], 2),
        "validationGbmBuyGapCiLow": number(buy_gap["ci_low"], 2),
        "validationGbmBuyGapCiHigh": number(buy_gap["ci_high"], 2),
        "validationGbmWriteGapDifference": number(write_gap["difference"], 2),
        "validationGbmWriteGapCiLow": number(write_gap["ci_low"], 2),
        "validationGbmWriteGapCiHigh": number(write_gap["ci_high"], 2),
        "validationGbmBuyDealerEdgeMeasured": number(buy_profit["mean_measured"], 2),
        "validationGbmWriteDealerEdgeMeasured": number(write_profit["mean_measured"], 2),
        "validationGbmBuyCostFiveLelandRatioError": number(
            checks[("gbm", "buy", 5, CHANGE_OF_THE_GAP)]["leland_ratio_error"], 3),
        "validationLelandRatioLargestError": number(max(check["leland_ratio_error"] for check in cost_checks), 3),
        "validationHestonGapMeasured": number(heston_gap["mean_measured"], 2),
        "validationHestonGapKnown": number(heston_gap["mean_known"], 2),
        "validationHestonImpliedVolatilityMeasured": number(heston_volatility["mean_measured"], 2),
        "validationHestonImpliedVolatilityKnown": number(heston_volatility["mean_known"], 2),
    }

    for check in cost_checks:
        name = f"validationGbm{camel(check['side'])}Cost{LEVEL_WORDS[check['cost']]}LelandRatio"
        numbers[name] = number(check["leland_ratio"], 3)

    return numbers


def calibration_numbers(calibration):
    estimates, optimum, defaults = calibration["estimates"], calibration["grid_optimum"], Config()
    numbers = {f"calibration{camel(name)}": significant(value) for name, value in estimates.items()}
    numbers.update({f"calibrationLiterature{camel(name)}": as_written(getattr(defaults, name)) for name in estimates})

    numbers.update({
        "calibrationDistance": significant(calibration["distance"]),
        "calibrationGridOptimumFundamentalistNoise": significant(optimum["fundamentalist_noise"]),
        "calibrationGridOptimumChartistNoise": significant(optimum["chartist_noise"]),
        "calibrationGridOptimumDistance": significant(optimum["distance"]),
        "calibrationGridOptimumMomentsOff": integer(len(optimum["moments_off"])),
        "calibrationGridOptimumMomentsOffNames": in_words([MOMENT_WORDS[name][0] for name in optimum["moments_off"]]),
        "calibrationToleranceInErrors": integer(TOLERANCE_IN_ERRORS),
        "calibrationMomentsAllowedOff": integer(MOMENTS_ALLOWED_OFF),
        "calibrationGridMoves": integer(GRID_MOVES),
        "calibrationGrids": integer(len(calibration["grids"])),
        "calibrationCoarsePoints": integer(COARSE_POINTS),
        "calibrationCoarseHalfWidth": as_written(COARSE_HALF_WIDTH),
        "calibrationFinePoints": integer(FINE_POINTS),
        "calibrationFineHalfWidth": as_written(FINE_HALF_WIDTH),
        "calibrationNelderMeadEvaluations": integer(
            0 if calibration["nelder_mead"] is None else calibration["nelder_mead"]["evaluations"]
        ),
        "calibrationRuns": integer(RUNS),
        "calibrationDays": integer(calibration["days"]),
        "calibrationBurnIn": integer(calibration["burn_in"]),
        "calibrationSampleDays": integer(SAMPLE_DAYS),
        "calibrationResamples": integer(RESAMPLES),
        "calibrationShortBlockDays": integer(min(BLOCK_MOMENTS)),
        "calibrationLongBlockDays": integer(max(BLOCK_MOMENTS)),
        "calibrationAcfLags": in_words([str(lag) for lag in ACF_LAGS]),
        "calibrationTailShare": integer(round(100 * HILL_TAIL)),
        "calibrationAcOneEmpirical": number(calibration["empirical"]["ac1"], 3),
        "calibrationAcOneSimulated": number(calibration["simulated"]["ac1"], 3),
        "calibrationHillEmpirical": number(calibration["empirical"]["hill"], 3),
    })

    return numbers


def run_numbers(replications):
    failed = replications[replications.failed]
    multiple_roots = world_table(replications, "multiple_root_share")
    users_84 = multiple_roots["users_84"]
    positive_84 = users_84[users_84 > 0]

    return {
        "runWorlds": integer(replications.world.nunique()),
        "runConfigurations": integer(replications.configuration.nunique()),
        "runTotal": integer(len(replications)),
        "runFailed": integer(len(failed)),
        "runFailedWorldNumbers": ", ".join(str(world) for world in sorted(set(failed.world))) or "none",
        "runUsersSixtyThreeMultipleRootWorlds": integer((multiple_roots["users_63"] > 0).sum()),
        "runUsersEightyFourMultipleRootWorlds": integer(len(positive_84)),
        "runUsersEightyFourMultipleRootShare": significant(100 * positive_84.mean(), 2) if len(positive_84) else "0",
        "runBaseRealisedVolatility": number(100 * world_mean(replications, "realised_volatility"), 1),
        "runNoImpactRealisedVolatility": number(100 * world_mean(replications, "realised_volatility", "no_impact"), 1),
        "runNoImpactGap": points(world_mean(replications, "gap", "no_impact")),
        "runBaseIssueVolatility": number(100 * world_mean(replications, "mean_realised_volatility"), 1),
        "runBaseMeanFeedbackRatio": significant(world_mean(replications, "mean_feedback_ratio")),
        "runBaseDealerEdge": basis_points(world_mean(replications, "dealer_edge")),
        "runBaseAcOne": number(world_mean(replications, "ac1"), 3),
        "runBaseHill": number(world_mean(replications, "hill"), 3),
        "runBaseAcfOne": number(world_mean(replications, "acf_1"), 3),
        "runBaseAcfOneHundred": number(world_mean(replications, "acf_100"), 3),
        "runBaseExcessKurtosis": number(world_mean(replications, "excess_kurtosis"), 2),
        "runBaseAbsoluteToDeviation": number(world_mean(replications, "absolute_to_deviation"), 3),
        "runBaseAbsoluteToDeviationMonthly": number(world_mean(replications, "absolute_to_deviation_monthly"), 3),
    }


def interval_numbers(prefix, result, estimate="mean"):
    return {f"{prefix}{camel(estimate)}": points(result[estimate]),
            f"{prefix}CiLow": points(result["ci_low"]), f"{prefix}CiHigh": points(result["ci_high"])}


def hypothesis_numbers(tests, replications):
    h1, h2, h3 = tests["h1"], tests["h2"], tests["h3"]
    realised = world_mean(replications, "mean_realised_volatility")

    return {
        **interval_numbers("hOne", h1, "mean_difference"),
        "hOneStatistic": significant(h1["statistic"]),
        "hOneDegreesOfFreedom": integer(h1["degrees_of_freedom"]),
        "hOnePValue": p_value(h1["p_value"]),
        "hOneHolmPValue": p_value(h1["holm_p_value"]),
        "hOneAlpha": as_written(h1["alpha"]),
        "hOneN": integer(h1["n"]),
        "hOneStandardised": significant(h1["standardised"]),
        "hOnePositiveShare": number(100 * h1["positive_share"], 1),
        "hOneShapiroP": p_value(h1["shapiro_p"]),
        "hOneWilcoxonP": p_value(h1["wilcoxon_p"]),
        "hOneBootstrapLow": points(h1["bootstrap_low"]),
        "hOneBootstrapHigh": points(h1["bootstrap_high"]),
        "hOnePredictedLow": prediction(h1["predicted_low"]),
        "hOnePredictedHigh": prediction(h1["predicted_high"]),
        "hOneRatioToPredictedHigh": optional(significant, h1["ratio_to_predicted_high"]),
        "hOneShareOfDataGap": number(100 * h1["share_of_data_gap"], 1),
        "hOneVolatilityPoints": number(100 * realised * (sqrt(1 + h1["mean_difference"]) - 1), 2),
        **interval_numbers("hTwo", h2, "hodges_lehmann"),
        "hTwoStatistic": significant(h2["statistic"]),
        "hTwoPValue": p_value(h2["p_value"]),
        "hTwoHolmPValue": p_value(h2["holm_p_value"]),
        "hTwoN": integer(h2["n"]),
        "hTwoNegativeShare": number(100 * h2["negative_share"], 1),
        "hTwoSkewness": number(h2["skewness"], 2),
        "hTwoSignTestP": p_value(h2["sign_test_p"]),
        "hTwoPairedTP": p_value(h2["paired_t_p"]),
        "hTwoPredictedLow": prediction(h2["predicted_low"]),
        "hTwoPredictedHigh": prediction(h2["predicted_high"]),
        "hTwoRatioToPredictedLow": optional(significant, h2["ratio_to_predicted_low"]),
        "hTwoRatioToPredictedHigh": optional(significant, h2["ratio_to_predicted_high"]),
        **interval_numbers("hThree", h3, "beta"),
        "hThreeStandardError": points(h3["standard_error"]),
        "hThreeStatistic": significant(h3["statistic"]),
        "hThreeDegreesOfFreedom": integer(h3["degrees_of_freedom"]),
        "hThreePValue": p_value(h3["p_value"]),
        "hThreeHolmPValue": p_value(h3["holm_p_value"]),
        "hThreeN": integer(h3["n"]),
        "hThreeShapiroP": p_value(h3["shapiro_p"]),
        "hThreeBootstrapLow": points(h3["bootstrap_low"]),
        "hThreeBootstrapHigh": points(h3["bootstrap_high"]),
        "hThreeFootprintSingle": points(h3["footprint_single"]),
        "hThreeFootprintDaily": points(h3["footprint_daily"]),
        "hThreeRatio": number(h3["ratio"], 3),
        "hThreeRatioCiLow": number(h3["ratio_ci_low"], 3),
        "hThreeRatioCiHigh": number(h3["ratio_ci_high"], 3),
        "hThreePredictedRatioLow": optional(number, h3["predicted_ratio_low"], 3),
        "hThreePredictedRatioHigh": optional(number, h3["predicted_ratio_high"], 3),
        "hThreePredictedLow": prediction(h3["predicted_low"]),
        "hThreePredictedHigh": prediction(h3["predicted_high"]),
        "testsSmallestEffectOfInterest": points(tests["smallest_effect_of_interest"]),
        "testsLargestHolmPValue": p_value(max(test["holm_p_value"] for test in (h1, h2, h3))),
        "testsBootstrapResamples": integer(BOOTSTRAP_RESAMPLES),
    }


def sensitivity_numbers(tests):
    numbers = {}
    for prefix, levels in (("users", tests["sensitivity_market_size"]), ("cost", tests["sensitivity_costs"])):
        for level in levels:
            name = prefix + LEVEL_WORDS[level["level"]]
            numbers[f"{name}Level"] = integer(level["level"])
            numbers[f"{name}Mean"] = points(level["mean"])
            if "predicted_trailing" in level:
                numbers[f"{name}PredictedTrailing"] = prediction(level["predicted_trailing"])

    return numbers


def exploratory_numbers(exploratory):
    footprints = exploratory["footprints"]
    amplification = exploratory["amplification"]
    registered = footprints["gap"]["mean"]
    weighted = footprints["exposure_weighted_gap"]["mean"]
    path_only = footprints["path_premium"]["mean"]

    weighting_share = number(100 * (registered - weighted) / registered, 1) if registered else "---"
    remainder_share = number(100 * (weighted - path_only) / registered, 1) if registered else "---"
    path_share = number(100 * path_only / registered, 1) if registered else "---"

    return {
        "exploratoryFootprintsGapMean": points(registered),
        **interval_numbers("exploratoryFootprintsExposureWeightedGap", footprints["exposure_weighted_gap"]),
        "exploratoryFootprintsPathPremiumMean": points(path_only),
        "exploratoryWeightingShare": weighting_share,
        "exploratoryRemainderShare": remainder_share,
        "exploratoryPathShare": path_share,
        "exploratoryImpactOffExposureWeightedGap": points(exploratory["impact_off"]["exposure_weighted_gap"]),
        **interval_numbers("exploratoryAmplificationOrders", amplification["orders"]),
        **interval_numbers("exploratoryAmplificationWithinRun", amplification["within_run"]),
        **interval_numbers("exploratoryAmplificationOrderWeighted", amplification["order_weighted"]),
    }


def predicted_pass_through(absolute_to_deviation):
    return number(absolute_to_deviation / sqrt(2 / pi), 3)


def secondary_numbers(tests, data, exploratory, replications):
    path = tests["path_statistic"]
    amplification = tests["amplification"]
    leland = tests["leland"]
    leland_write = tests["leland_write"]
    parts = tests["decomposition"]

    dealer_edge = world_interval(replications, "dealer_edge", "cost_0_no_impact")
    model_ratio = world_mean(replications, "absolute_to_deviation", "no_impact")

    return {
        **interval_numbers("placebo", tests["placebo"]),
        **interval_numbers("path", path),
        "pathRatioToFootprint": significant(path["mean"] / path["footprint"]),
        **interval_numbers("amplification", amplification),
        "amplificationPredicted": points(amplification["predicted"]),
        "lelandSlope": number(leland["slope"], 3),
        "lelandCiLow": number(leland["ci_low"], 3),
        "lelandCiHigh": number(leland["ci_high"], 3),
        "lelandWriteSlope": number(leland_write["slope"], 3),
        "lelandWriteCiLow": number(leland_write["ci_low"], 3),
        "lelandWriteCiHigh": number(leland_write["ci_high"], 3),
        "lelandPredicted": predicted_pass_through(data["mean_absolute_to_standard_deviation"]),
        "lelandPredictedAtModelRatio": predicted_pass_through(model_ratio),
        **interval_numbers("decompositionBreakEven", parts["break_even"]),
        "decompositionBreakEvenDealerEdge": basis_points(dealer_edge["mean"]),
        "decompositionBreakEvenDealerEdgeCiLow": basis_points(dealer_edge["ci_low"]),
        "decompositionBreakEvenDealerEdgeCiHigh": basis_points(dealer_edge["ci_high"]),
        "decompositionCostOfHedgingMean": points(parts["cost_of_hedging"]["mean"]),
        "decompositionFootprintMean": points(parts["footprint"]["mean"]),
        "decompositionTotal": points(parts["total"]),
        "decompositionRelativeGap": points(parts["relative_gap"]),
        "decompositionRelativeGapNonOverlapping": points(parts["relative_gap_non_overlapping"]),
        **exploratory_numbers(exploratory),
    }


def garch_numbers(garch):
    estimates = garch["estimates"]
    effect = garch["footprint"]

    return {
        "garchAlpha": number(estimates["alpha"], 3),
        "garchBeta": number(estimates["beta"], 3),
        "garchPersistence": number(estimates["alpha"] + estimates["beta"], 3),
        "garchGapImpactOn": points(garch["gap_impact_on"]),
        "garchGapImpactOff": points(garch["gap_impact_off"]),
        **interval_numbers("garchFootprint", effect),
        "garchFootprintWorlds": integer(effect["n"]),
    }


def numbers_file(macro_groups):
    blocks = ["\n".join(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in group.items())
              for group in macro_groups]
    return "\n\n".join(blocks) + "\n"


def row(*cells):
    return " & ".join(cells) + r" \\"


def stacked(*lines):
    return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(lines) + r"\end{tabular}"


def panel(title, columns):
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"


def text_column(width):
    return rf">{{\raggedright\arraybackslash}}p{{{width}}}"


def tabular(columns, header, body):
    return "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header, r"\midrule", *body, r"\bottomrule",
                      r"\end{tabular}"]) + "\n"


def code(name):
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def mbox(text):
    return r"\mbox{" + text + "}"


def time_rows(config):
    return [
        ("$T$", "days in a run", integer(config.steps),
         f"design: {integer(config.steps / config.days_per_year)} years of trading days"),
        ("burn-in", "days discarded first", integer(config.burn_in),
         f"design: {integer(config.burn_in / config.days_per_year)} years discarded"),
        ("opening day", "option market opens", integer(config.market_open),
         f"design: after the longest window, {integer(config.window_high)} days"),
        ("days per year", "trading days in a year", integer(config.days_per_year), "convention"),
        ("$S_0$", "initial price", integer(config.start_price), r"normalisation; $p^* = \ln S_0$"),
    ]


def population_rows(config):
    committed = r"design: each type at least 10\% of the population, Section~2.2 of the assignment"
    return [
        ("committed fundamentalists", "always follow the fundamentalist rule",
         integer(config.committed_fundamentalists), committed),
        ("committed chartists", "always follow the chartist rule", integer(config.committed_chartists), committed),
        ("switchers", "choose a rule every day", integer(config.switchers), "design"),
        ("end-users", "roll options", integer(config.end_users),
         f"design: baseline market size; varied {min(END_USERS)}--{max(END_USERS)}"),
        ("dealers", "quote and hedge options", integer(config.dealers), "design"),
    ]


def speculator_rows(config, estimated):
    rows = []
    for name, (symbol, meaning) in SPECULATOR_PARAMETERS.items():
        value = getattr(config, name)

        if name in estimated:
            origin = (rf"estimated, Section~\ref{{sec:calibration}} "
                      f"(literature value {as_written(getattr(Config(), name))})")
            rows.append((symbol, meaning, significant(value), origin))
        else:
            rows.append((symbol, meaning, as_written(value), r"literature: \citet{frankewesterhoff2012}"))

    return rows


def option_rows(config):
    return [
        ("$n$", "days to expiry", integer(config.option_days), "design: the horizon of the VIX"),
        ("issue interval", "days between issues", integer(config.issue_every),
         "design: one issue alive; daily issues for H3"),
        ("$s$", "side of the end-users", f"${config.side:+d}$",
         "design: buyers ($s = +1$) in the baseline, writers ($s = -1$) for H2"),
        ("lots per end-user", "lots of each end-user", integer(config.lots_per_user),
         rf"design: {integer(config.end_users)} $\times$ {integer(config.lots_per_user)} = "
         f"{integer(config.open_interest)} lots of open interest"),
        ("shortest window", "lower bound of $w_i$", integer(config.window_low),
         r"design: historical variance (Definition~8.5) on windows drawn uniformly"),
        ("longest window", "upper bound of $w_i$", integer(config.window_high),
         "design: as for the shortest window"),
        ("$n_0$", "pseudo-issues in the learning rule", integer(config.prior_issues),
         r"design, fixed during validation (Section~\ref{sec:verification})"),
        (r"$\kappa$", "one-way cost rate of a hedge trade", as_written(config.cost_rate),
         f"design: baseline level; varied {min(COST_BASIS_POINTS)}--{max(COST_BASIS_POINTS)} basis points "
         "in the sensitivity analysis"),
    ]


def feedback_rows(config, first_year, last_year):
    return [
        (r"$\theta$", "hedging impact", as_written(config.hedging_pressure), "switch: 1 impact on, 0 off"),
        (r"$a^{\mathrm{ref}}$", "feedback ratio of the fresh at-the-money book",
         as_written(config.target_feedback),
         r"design: order of magnitude from \citet{freystremme1997}, Table~1; varied through the number of end-users"),
        (r"$Q^{\mathrm{ref}}$", "reference lots", integer(config.reference_open_interest),
         rf"derived: {integer(config.end_users)} $\times$ {integer(config.lots_per_user)}"),
        (r"$\sigma^{\mathrm{ref}}$", "reference volatility", as_written(config.reference_volatility),
         rf"data: annualised standard deviation of S\&P 500 returns, {first_year}--{last_year}"),
        ("$r$", "interest rate", as_written(INTEREST_RATE), "assumption: zero rate, no dividends"),
        (r"$\eta$", "step of the search for the clearing price", as_written(SEARCH_STEP),
         r"numerical setting (Algorithm~\ref{alg:clearing})"),
        ("search limit", "largest move of the log price searched in a day", as_written(SEARCH_LIMIT),
         "numerical setting; a run with no clearing price inside it is recorded as failed"),
    ]


def derived_rows(config):
    multiplier = (r"derived: $M = a^{\mathrm{ref}} L \sigma^{\mathrm{ref}} \sqrt{\tau} / "
                  r"(Q^{\mathrm{ref}} N'(d_1))$, $d_1 = \tfrac12 \sigma^{\mathrm{ref}} \sqrt{\tau}$, "
                  r"$\tau = n\,\Delta t$")
    return [
        ("$N_s$", "speculators", integer(config.speculators), "derived: the three groups of speculators"),
        ("agents", "all agents", integer(config.agents), "derived: speculators, end-users and dealers"),
        ("$L$", "market depth", integer(config.depth), r"derived: $L = N_s / \mu$"),
        ("$M$", "options in a lot", significant(config.contract_multiplier), multiplier),
        ("$Q_k$", "lots of an issue", integer(config.lots_per_issue), "derived: open interest / issues alive"),
        ("lots per dealer", "offer of a dealer", integer(config.lots_per_dealer), "derived: $2 Q_k$ / dealers"),
        (r"$\Delta t$", "one day in years", f"1/{integer(config.days_per_year)}", "derived: 1 / days per year"),
    ]


def parameters_table(config, calibration, first_year, last_year):
    groups = [
        time_rows(config),
        population_rows(config),
        speculator_rows(config, calibration["estimated_parameters"]),
        option_rows(config),
        feedback_rows(config, first_year, last_year),
        derived_rows(config),
    ]

    body = []
    for rows in groups:
        if body:
            body.append(r"\addlinespace")
        body += [row(*cells) for cells in rows]

    columns = "@{}" + text_column("2.8cm") + text_column("3.6cm") + "r" + text_column("8.6cm") + "@{}"
    header = [r"\toprule", row("Parameter", "Meaning", "Value", "Provenance"), r"\midrule"]
    caption = (r"\caption{Parameters of the baseline market: value and provenance. Produced by "
               r"\texttt{report\_numbers.parameters\_table}.}\label{tab:parameters}\\")

    return "\n".join([r"\begingroup\footnotesize", rf"\begin{{longtable}}{{{columns}}}", caption, *header,
                      r"\endfirsthead", *header, r"\endhead", r"\bottomrule", r"\endfoot", *body,
                      r"\end{longtable}", r"\endgroup"]) + "\n"


def fact_range(replications, column, data_value):
    samples, _ = complete_worlds(world_table(replications, column)["base"])
    low, high = np.percentile(samples[0], PERCENTILES)
    return float(samples[0].mean()), float(low), float(high), bool(low <= data_value <= high)


def moments_table(calibration, replications, data, config):
    worlds = ((replications.configuration == "base") & ~replications.failed).sum()
    baseline_worlds = stacked("Mean over", f"{integer(worlds)} baseline", "worlds")
    header = row("Targeted moment", "Data", r"95\% interval", stacked("Model at", "estimates"), baseline_worlds)

    margin = stats.norm.ppf(0.975)
    body = []

    for name, empirical in calibration["empirical"].items():
        error = calibration["standard_errors"][name]
        body.append(row(
            MOMENT_WORDS[name][1],
            number(empirical, 3),
            bracket(number(empirical - margin * error, 3), number(empirical + margin * error, 3)),
            number(calibration["simulated"][name], 3),
            number(world_mean(replications, name), 3),
        ))

    percentiles = f"{PERCENTILES[0]}th--{PERCENTILES[1]}th"
    body += [r"\midrule", row("Fact not targeted", "Data", stacked("Baseline worlds,", percentiles, "percentile"), stacked("Data", "inside"), baseline_worlds), r"\midrule"]

    facts = (
        ("excess_kurtosis", "excess_kurtosis", 2, "Excess kurtosis"),
        ("absolute_to_deviation", "mean_absolute_to_standard_deviation", 3,
         "Mean $|r|$ over standard deviation, daily"),
        ("absolute_to_deviation_monthly", "mean_absolute_to_standard_deviation_monthly", 3,
         f"Mean $|r|$ over standard deviation, {config.option_days} days"),
    )

    for column, key, decimals, label in facts:
        mean, low, high, inside = fact_range(replications, column, data[key])
        body.append(row(label, number(data[key], decimals), bracket(number(low, decimals), number(high, decimals)), yes_no(inside), number(mean, decimals)))

    return tabular("@{}" + text_column("5.2cm") + "rcrr@{}", header, body)


def conclusion(test, smallest_effect):
    decision = "rejected" if test["rejected"] else "not rejected"
    band = points(smallest_effect)

    places = {
        "above": f"above {band}",
        "below": f"below {points(-smallest_effect)}",
        "negligible": rf"inside $\pm${band}",
        "inconclusive": rf"not clear of $\pm${band}",
    }

    return f"$H_0$ {decision}; interval {places[test['verdict']]}"


def tests_table(tests):
    statistics = {
        "h1": rf"$t({integer(tests['h1']['degrees_of_freedom'])}) = {significant(tests['h1']['statistic'])}$",
        "h2": rf"$W = {significant(tests['h2']['statistic'])}$",
        "h3": rf"$t({integer(tests['h3']['degrees_of_freedom'])}) = {significant(tests['h3']['statistic'])}$",
    }

    hypotheses = {
        "h1": ("H1", r"$\mathrm{E}[F] \le 0$ against $\mathrm{E}[F] > 0$", r"paired $t$-test, one-sided",
               r"mean of $F$"),
        "h2": ("H2", r"$F_{\mathrm{write}}$ centred $\ge 0$ against $< 0$", "Wilcoxon signed-rank test, one-sided",
               mbox("Hodges--Lehmann")),
        "h3": ("H3", r"$\beta \le 0$ against $\beta > 0$",
               "OLS with world effects, errors clustered by world, one-sided $t$-test", r"$\beta$"),
    }

    header = row("", r"$H_0$ against $H_1$", "Test", "$p$", r"Holm $p$",
                 r"Effect size in percentage points (95\% interval)", "$n$",
                 rf"Conclusion at $\alpha = {as_written(tests['h1']['alpha'])}$")

    body = []

    for name, (label, hypothesis, method, effect) in hypotheses.items():
        test = tests[name]
        interval = bracket(points(test["ci_low"]), points(test["ci_high"]))
        estimate = rf"{effect}\newline {mbox(points(test[EFFECT_SIZES[name]]))} {mbox(interval)}"
        body.append(row(
            label, hypothesis, f"{method}: {statistics[name]}",
            p_value(test["p_value"]), p_value(test["holm_p_value"]),
            estimate, integer(test["n"]),
            conclusion(test, tests["smallest_effect_of_interest"]),
        ))

    columns = ("@{}l" + text_column("2.4cm") + text_column("3.3cm") + "rr" + text_column("3.2cm") + "r" + text_column("2cm") + "@{}")
    return tabular(columns, header, body)


def sensitivity_table(tests):
    header = row("Level", "Footprint", r"95\% interval", "$n$", stacked("Above", "zero"), stacked("Predicted,", "trailing"), stacked("Predicted,", "VIX"))

    body = [panel("Number of end-users", 7)]

    for level in tests["sensitivity_market_size"]:
        body.append(row(integer(level["level"]), points(level["mean"]), bracket(points(level["ci_low"]), points(level["ci_high"])), integer(level["n"]), yes_no(level["above_zero"]), prediction(level["predicted_trailing"]), prediction(level["predicted_vix"])))

    body += [r"\addlinespace", panel("Cost of a hedge trade, basis points", 7)]

    for level in tests["sensitivity_costs"]:
        body.append(row(integer(level["level"]), points(level["mean"]), bracket(points(level["ci_low"]), points(level["ci_high"])), integer(level["n"]), yes_no(level["above_zero"]), "", ""))

    return tabular("@{}rrcrcrr@{}", header, body)


def validation_table(checks):
    header = row("Path", "End-users", stacked("Cost,", "bp"), "Quantity", "Measured", stacked("Known", "answer"), stacked("Difference", r"(95\% interval)"))

    body = []

    for check in checks.values():
        difference = (f"{number(check['difference'], 2)} "
                      f"{bracket(number(check['ci_low'], 2), number(check['ci_high'], 2))}")
        body.append(row(WORLD_NAMES[check["world"]], SIDE_NAMES[check["side"]], integer(check["cost"]), check["label"], number(check["mean_measured"], 2), number(check["mean_known"], 2), difference))

    return tabular("@{}llllrrc@{}", header, body)


def files_read(paths):
    return ", ".join(code(path) for path in paths) or "none"


def code_map_table():
    header = row(stacked("Figure", "or table"), "Function", "Reads")

    tables = (
        ("population", "config_numbers", ("config.py",)),
        ("parameters", "parameters_table", ("config.py", "data/sp500.csv", "results/calibration.json")),
        ("validation", "validation_table", ("results/validation.csv",)),
        ("moments", "moments_table", ("results/calibration.json", "results/data_summary.json",
                                      "results/replications.csv")),
        ("tests", "tests_table", ("results/tests.json",)),
        ("sensitivity", "sensitivity_table", ("results/tests.json",)),
        ("code", "code_map_table", ()),
    )

    figure_rows = [row(rf"Figure~\ref{{fig:{name}}}", code(name), files_read(paths))
                   for name, paths in FIGURE_SOURCES.items()]
    table_rows = [row(rf"Table~\ref{{tab:{name}}}", code(function), files_read(paths))
                  for name, function, paths in tables]
    body = [panel(r"Figures, \texttt{analysis/figures.py}", 3), *figure_rows, r"\addlinespace",
            panel(r"Tables, \texttt{analysis/report\_numbers.py}", 3), *table_rows]

    columns = "@{}l" + text_column("4.2cm") + text_column("10.4cm") + "@{}"
    return tabular(columns, header, body)


def read_results(results):
    return {
        "tests": json.loads((results / TESTS_FILE).read_text()),
        "calibration": json.loads((results / CALIBRATION_FILE).read_text()),
        "data": json.loads((results / SUMMARY_FILE).read_text()),
        "exploratory": json.loads((results / EXPLORATORY_FILE).read_text()),
        "garch": json.loads((results / GARCH_FILE).read_text()),
        "replications": pd.read_csv(results / REPLICATIONS_FILE),
        "validation": pd.read_csv(results / VALIDATION_FILE),
        "prediction": pd.read_csv(results / PREDICTION_FILE),
    }


def write_all(results=RESULTS, output=GENERATED):
    inputs = read_results(results)
    config = baseline()
    checks = known_answer_comparisons(inputs["validation"])

    returns = load_returns()
    first_year = returns.index[0].year
    last_year = returns.index[-1].year

    macro_groups = [
        data_numbers(inputs["data"], first_year, last_year),
        config_numbers(config),
        prediction_numbers(inputs["prediction"]),
        validation_numbers(inputs["validation"], checks),
        calibration_numbers(inputs["calibration"]),
        run_numbers(inputs["replications"]),
        hypothesis_numbers(inputs["tests"], inputs["replications"]),
        sensitivity_numbers(inputs["tests"]),
        secondary_numbers(inputs["tests"], inputs["data"], inputs["exploratory"], inputs["replications"]),
        garch_numbers(inputs["garch"]),
    ]

    files = {
        "numbers": numbers_file(macro_groups),
        "parameters": parameters_table(config, inputs["calibration"], first_year, last_year),
        "moments": moments_table(inputs["calibration"], inputs["replications"], inputs["data"], config),
        "tests": tests_table(inputs["tests"]),
        "sensitivity": sensitivity_table(inputs["tests"]),
        "validation": validation_table(checks),
        "code_map": code_map_table(),
    }

    output.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (output / f"{name}.tex").write_text(text)


if __name__ == "__main__":
    write_all()

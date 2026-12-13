import json
from itertools import zip_longest
from math import floor, log, log10, pi, sqrt

import numpy as np
import pandas as pd
from scipy import stats

from analysis.calibration import RUNS
from analysis.experiments import END_USERS, REPLICATIONS_FILE
from analysis.exploratory import EXPLORATORY_FILE
from analysis.garch import GARCH_FILE
from analysis.statistics import TESTS_FILE, world_table
from analysis.stylized_facts import ACF_LAGS, HILL_TAIL, SUMMARY_FILE, load_returns
from analysis.validation import GAP, IMPLIED_VOLATILITY, VALIDATION_FILE, known_answer_checks
from config import CALIBRATION_FILE, RESULTS, ROOT, Config, baseline
from model.clearing import SEARCH_LIMIT, SEARCH_STEP
from model.option_book import INTEREST_RATE

GENERATED = ROOT / "report" / "generated"
PERCENTILES = (5, 95)

STATISTIC_LABELS = {
    "mean_abs": "Mean absolute return",
    "ac1": "Autocorrelation of $r$, lag 1",
    "hill": rf"Hill index, largest {round(100 * HILL_TAIL)}\% of $|r|$",
    **{f"acf_{lag}": f"Autocorrelation of $|r|$, lag {lag}" for lag in ACF_LAGS},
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


def number(value, decimals):
    if not np.isfinite(value):
        raise ValueError(f"cannot write the number {value}")

    text = f"{abs(value):,.{decimals}f}".replace(",", "{,}")

    return r"\ensuremath{-}" + text if round(value, decimals) < 0 else text


def integer(value):
    if value != round(value):
        raise ValueError(f"{value} is not a whole number")

    return number(value, 0)


def points(value):
    return number(100 * value, 2)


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


def prediction(value):
    return "--" if value is None else points(value)


def bracket(low, high):
    return f"[{low}, {high}]"


def camel(key):
    return "".join(word.capitalize() for word in key.split("_"))


def interval_numbers(prefix, result, estimate="mean"):
    return {
        f"{prefix}{camel(estimate)}": points(result[estimate]),
        f"{prefix}CiLow": points(result["ci_low"]),
        f"{prefix}CiHigh": points(result["ci_high"]),
    }


def world_mean(replications, column, name="base"):
    return world_table(replications, column)[name].mean()


def data_numbers(data, first_year, last_year):
    return {
        "dataFirstYear": str(first_year),
        "dataLastYear": str(last_year),
        "dataMeanVix": number(100 * data["mean_vix"], 1),
        "dataRealisedVolatility": number(100 * data["mean_forward_realised_volatility"], 1),
        "dataVolatilityPoints": points(data["mean_vix"] - data["mean_forward_realised_volatility"]),
        "dataShareVixAbove": number(100 * data["share_of_days_vix_above_realised"], 1),
        "dataGapPercent": points(data["relative_gap"]),
        "dataGapLow": number(100 * data["relative_gap_low"], 0),
        "dataGapHigh": number(100 * data["relative_gap_high"], 0),
        "dataAcfOne": number(data["moments"]["acf_1"], 3),
        "dataExcessKurtosis": number(data["excess_kurtosis"], 2),
        "dataLeverageEffect": number(data["leverage_effect"], 3),
    }


def config_numbers(config):
    return {
        "configAgents": integer(config.agents),
        "configSwitchers": integer(config.switchers),
        "configEndUsers": integer(config.end_users),
        "configSteps": integer(config.steps),
        "configBurnIn": integer(config.burn_in),
        "configDaysPerYear": integer(config.days_per_year),
        "configOptionDays": integer(config.option_days),
        "configTargetFeedback": as_written(config.target_feedback),
    }


def validation_numbers(validation):
    checks = {(check["world"], check["side"], check["cost"], check["quantity"]): check for check in known_answer_checks(validation)}

    writers_gap = checks[("gbm", "write", 0, GAP)]
    heston_volatility = checks[("heston", "buy", 0, IMPLIED_VOLATILITY)]

    return {
        "validationGbmWriteGapDifference": points((writers_gap["measured"] - writers_gap["known"]).mean()),
        "validationHestonImpliedVolatilityMeasured": points(heston_volatility["measured"].mean()),
        "validationHestonImpliedVolatilityKnown": points(heston_volatility["known"].mean()),
    }


def calibration_numbers(calibration):
    return {
        "calibrationDays": integer(calibration["days"]),
        "calibrationRuns": integer(RUNS),
        "calibrationHillEmpirical": number(calibration["empirical"]["hill"], 3),
    }


def run_numbers(replications):
    failed_worlds = sorted(set(replications[replications.failed].world))
    several_solutions = world_table(replications, "multiple_root_share")[f"users_{max(END_USERS)}"] > 0

    path = world_table(replications, "path_premium")
    path_single = path["base"] - path["no_impact"]
    path_daily = path["daily"] - path["daily_no_impact"]

    return {
        "runWorlds": integer(replications.world.nunique()),
        "runConfigurations": integer(replications.configuration.nunique()),
        "runTotal": integer(len(replications)),
        "runFailedWorldNumbers": ", ".join(str(world) for world in failed_worlds) or "none",
        "runLargestMarket": integer(max(END_USERS)),
        "runLargestMarketSeveralSolutions": integer(several_solutions.sum()),
        "runNoImpactGap": points(world_mean(replications, "gap", "no_impact")),
        "runNoImpactLelandPredicted": number(world_mean(replications, "absolute_to_deviation", "no_impact") / sqrt(2 / pi), 3),
        "runMeanFeedbackRatio": number(world_mean(replications, "mean_feedback_ratio"), 2),
        "runMaxFeedbackRatio": number(world_mean(replications, "max_feedback_ratio"), 2),
        "runMaxFeedbackRatioDaily": number(world_mean(replications, "max_feedback_ratio", "daily"), 2),
        "runPathWrite": points((path["write"] - path["write_no_impact"]).mean()),
        "runPathConcentration": points((path_single - path_daily).mean()),
        "runBaseHill": number(world_mean(replications, "hill"), 3),
        "runBaseAcfOne": number(world_mean(replications, "acf_1"), 3),
        "runBaseExcessKurtosis": number(world_mean(replications, "excess_kurtosis"), 2),
        "runBaseLeverageEffect": number(world_mean(replications, "leverage_effect"), 3),
    }


def hypothesis_numbers(tests, replications):
    h1, h2, h3 = tests["h1"], tests["h2"], tests["h3"]
    realised_volatility = world_mean(replications, "mean_realised_volatility")

    return {
        **interval_numbers("hOne", h1, "mean_difference"),
        "hOneStatistic": significant(h1["statistic"]),
        "hOneDegreesOfFreedom": integer(h1["degrees_of_freedom"]),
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
        "hOneShareOfDataGap": number(100 * h1["share_of_data_gap"], 1),
        "hOneVolatilityPoints": points(realised_volatility * (sqrt(1 + h1["mean_difference"]) - 1)),

        **interval_numbers("hTwo", h2, "hodges_lehmann"),
        "hTwoStatistic": significant(h2["statistic"]),
        "hTwoHolmPValue": p_value(h2["holm_p_value"]),
        "hTwoN": integer(h2["n"]),
        "hTwoNegativeShare": number(100 * h2["negative_share"], 1),
        "hTwoSkewness": number(h2["skewness"], 2),
        "hTwoSignTestP": p_value(h2["sign_test_p"]),
        "hTwoPredictedLow": prediction(h2["predicted_low"]),
        "hTwoPredictedHigh": prediction(h2["predicted_high"]),

        **interval_numbers("hThree", h3, "beta"),
        "hThreeStatistic": significant(h3["statistic"]),
        "hThreeDegreesOfFreedom": integer(h3["degrees_of_freedom"]),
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
        "hThreePredictedLow": prediction(h3["predicted_low"]),
        "hThreePredictedHigh": prediction(h3["predicted_high"]),

        "testsSmallestEffectOfInterest": points(tests["smallest_effect_of_interest"]),
    }


def secondary_numbers(tests, data, exploratory):
    parts = tests["decomposition"]
    shares_of_data_gap = [level["mean"] / parts["relative_gap"] for level in tests["sensitivity_market_size"]]

    footprints = exploratory["footprints"]
    whole, exposure_weighted, within_issues = (footprints[name]["mean"] for name in ("gap", "exposure_weighted_gap", "path_premium"))

    return {
        "shareOfDataGapLow": number(100 * min(shares_of_data_gap), 0),
        "shareOfDataGapHigh": number(100 * max(shares_of_data_gap), 0),
        "shareOfDataGapDaily": number(100 * tests["h3"]["footprint_daily"] / parts["relative_gap"], 0),
        "decompositionTotal": points(parts["total"]),
        "decompositionBreakEven": points(parts["break_even"]["mean"]),
        **interval_numbers("placebo", tests["placebo"]),
        **interval_numbers("noLearning", exploratory["no_learning"]),
        **interval_numbers("path", tests["path_statistic"]),
        **interval_numbers("amplification", tests["amplification"]),
        "amplificationPredicted": points(tests["amplification"]["predicted"]),
        "lelandSlope": number(tests["leland"]["slope"], 3),
        "lelandCiLow": number(tests["leland"]["ci_low"], 3),
        "lelandCiHigh": number(tests["leland"]["ci_high"], 3),
        "lelandPredicted": number(data["mean_absolute_to_standard_deviation"] / sqrt(2 / pi), 3),
        "exploratoryPathShare": number(100 * within_issues / whole, 0),
        "exploratoryWeightingShare": number(100 * (whole - exposure_weighted) / whole, 0),
        "exploratoryRemainderShare": number(100 * (exposure_weighted - within_issues) / whole, 0),
    }


def garch_numbers(garch):
    alpha, beta = garch["estimates"]["alpha"], garch["estimates"]["beta"]

    return {
        "garchAlpha": number(alpha, 3),
        "garchBeta": number(beta, 3),
        "garchHalfLife": number(log(0.5) / log(alpha + beta), 0),
        "garchGapImpactOn": points(garch["gap_impact_on"]),
        "garchGapImpactOff": points(garch["gap_impact_off"]),
        **interval_numbers("garchFootprint", garch["footprint"]),
        "garchFootprintWorlds": integer(garch["footprint"]["n"]),
    }


def numbers_file(macro_groups):
    blocks = ["\n".join(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in group.items())
              for group in macro_groups]
    return "\n\n".join(blocks) + "\n"


def row(*cells):
    return " & ".join(cells) + r" \\"


def bold(text):
    return r"\textbf{" + text + "}"


def panel(title, columns):
    return rf"\multicolumn{{{columns}}}{{l}}{{\emph{{{title}}}}} \\"


def text_column(width):
    return rf">{{\raggedright\arraybackslash}}p{{{width}}}"


def tabular(columns, header, body):
    return "\n".join([rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header, r"\midrule", *body, r"\bottomrule",
                      r"\end{tabular}"]) + "\n"


def agents_table(config):
    agents = (
        ("Fundamentalists", config.committed_fundamentalists, "buy below the fundamental value, sell above it"),
        ("Chartists", config.committed_chartists, "buy after a rise, sell after a fall"),
        ("Switching speculators", config.switchers, "choose one of these two rules every day"),
        ("End-users", config.end_users, "buy one-month options and roll them at any price"),
        ("Option dealers", config.dealers, "sell options, hedge them with the Black-Scholes delta, learn the price at which they break even"),
    )

    body = [row(name, integer(count), integer(round(100 * count / config.agents)) + r"\%", rule) for name, count, rule in agents]
    body += [r"\midrule", row("Total", integer(config.agents), r"100\%", "")]

    return tabular("lrr" + text_column("8.8cm"), row(bold("Type"), bold("Number"), bold("Share"), bold("Behaviour")), body)


def parameter_groups(alignment, *groups):
    lines = []

    for title, parameters in groups:
        lines.append(rf"\multicolumn{{3}}{{{alignment}}}{{\emph{{{title}}}}}")
        lines += [" & ".join(cells) for cells in parameters]

    return lines


def parameters_table(config, calibration, garch):
    estimated = calibration["estimated_parameters"]

    from_paper = [(symbol, meaning, as_written(getattr(config, name)))
                  for name, (symbol, meaning) in SPECULATOR_PARAMETERS.items() if name not in estimated]
    from_data = [(*SPECULATOR_PARAMETERS[name], f"{significant(getattr(config, name))} ({as_written(getattr(Config(), name))})")
                 for name in estimated]

    garch_forecast = [
        (r"$\alpha_1$", "weight of the last squared return", number(garch["estimates"]["alpha"], 3)),
        (r"$\beta_1$", "weight of the last variance", number(garch["estimates"]["beta"], 3)),
    ]

    run = [
        ("$T$", "days in a run", integer(config.steps)),
        ("", "days discarded as burn-in", integer(config.burn_in)),
        ("", "day on which options open", integer(config.market_open)),
    ]

    option_market = [
        ("$n$", "days to expiry, as in the VIX", integer(config.option_days)),
        ("", "days between two auctions", integer(config.issue_every)),
        ("", "lots of one end-user", integer(config.lots_per_user)),
        ("$w_i$", "forecast window of a dealer, days", f"{integer(config.window_low)}--{integer(config.window_high)}"),
        ("$n_0$", "weight of the starting multiplier", integer(config.prior_issues)),
        (r"$\kappa$", "cost of a hedge trade, share", as_written(config.cost_rate)),
        ("", "interest rate", as_written(INTEREST_RATE)),
    ]

    stock_market = [
        ("$S_0$", "initial price, fundamental value", integer(config.start_price)),
        ("$L$", r"depth, speculators over $\mu$", integer(config.depth)),
        (r"$\bar{a}$", "feedback ratio of a new issue", as_written(config.target_feedback)),
        (r"$\bar{\sigma}$", r"S\&P 500 volatility, to set $\bar{a}$", as_written(config.reference_volatility)),
        ("$M$", r"scale of a lot, set by $\bar{a}$", significant(config.contract_multiplier)),
        ("", "step of the search for the price", as_written(SEARCH_STEP)),
        ("", "limit of this search, log price", as_written(SEARCH_LIMIT)),
    ]

    left = parameter_groups("l", (r"From Franke and Westerhoff~\cite{franke2012}", from_paper),
                            (r"Estimated on the S\&P 500 (value in~\cite{franke2012})", from_data),
                            (r"GARCH(1,1) of Section~\ref{sec:garch-results}, estimated", garch_forecast), ("Length of a run", run))
    right = parameter_groups("@{}l", ("Option market, chosen by design", option_market), ("Stock market, chosen by design", stock_market))

    body = [row(*pair) for pair in zip_longest(left, right, fillvalue=" & & ")]
    header = row(*2 * [bold("Symbol"), bold("Meaning"), bold("Value")])

    return tabular(r"llr@{\hspace{0.8cm}}llr", header, body)


def moments_table(calibration, replications, data):
    margin = stats.norm.ppf(0.975)
    body = [panel("Targeted in the calibration", 4)]

    for name, empirical in calibration["empirical"].items():
        error = calibration["standard_errors"][name]
        interval = bracket(number(empirical - margin * error, 3), number(empirical + margin * error, 3))

        body.append(row(STATISTIC_LABELS[name], number(empirical, 3), interval, number(world_mean(replications, name), 3)))

    facts = (
        ("excess_kurtosis", 2, "Excess kurtosis"),
        ("leverage_effect", 3, r"Leverage effect, correlation of $r_t$ and $|r_{t+1}|$"),
    )

    body += [r"\addlinespace", panel("Not targeted", 4)]

    for name, decimals, label in facts:
        body.append(row(label, number(data[name], decimals), "--", number(world_mean(replications, name), decimals)))

    header = row(bold("Statistic"), bold(r"S\&P 500"), bold(r"95\% interval"), bold("Model"))

    return tabular("lccc", header, body)


def effect_and_interval(result, estimate):
    return points(result[estimate]), bracket(points(result["ci_low"]), points(result["ci_high"]))


def tests_table(tests, garch):
    h1, h2, h3, footprint = tests["h1"], tests["h2"], tests["h3"], garch["footprint"]

    rows = (
        ("H1: hedging impact on against off", rf"paired $t$, $t({integer(h1['degrees_of_freedom'])}) = {significant(h1['statistic'])}$", h1, "mean_difference"),
        ("H2: the same, dealers buy the options", rf"Wilcoxon, $W = {significant(h2['statistic'])}$", h2, "hodges_lehmann"),
        ("H3: one expiry date against daily issues", rf"regression, $t({integer(h3['degrees_of_freedom'])}) = {significant(h3['statistic'])}$", h3, "beta"),
    )

    body = [row(comparison, method, *effect_and_interval(test, estimate), p_value(test["holm_p_value"]), integer(test["n"]))
            for comparison, method, test, estimate in rows]
    body += [r"\addlinespace", row("H1 with GARCH dealers, added later", "--", *effect_and_interval(footprint, "mean"), "--", integer(footprint["n"]))]

    header = row(*[bold(title) for title in ("Comparison", "Test", "Effect", r"95\% CI", "Holm $p$", "Worlds")])

    return tabular("llrrrr", header, body)


def sensitivity_table(tests, config):
    header = row(r"\multicolumn{4}{c}{\textbf{Number of end-users}}", r"\multicolumn{3}{c}{\textbf{Cost of a hedge trade, b.p.}}")
    header += "\n" + r"\cmidrule(lr){1-4}\cmidrule(lr){5-7}" + "\n"
    header += row("Level", r"$\bar a$", "Footprint", r"95\% CI", "Level", "Footprint", r"95\% CI")

    feedback_per_user = config.target_feedback / config.end_users

    body = [row(integer(size["level"]), number(feedback_per_user * size["level"], 3), *effect_and_interval(size, "mean"),
                integer(cost["level"]), *effect_and_interval(cost, "mean"))
            for size, cost in zip(tests["sensitivity_market_size"], tests["sensitivity_costs"], strict=True)]

    return tabular("ccrccrc", header, body)


def read_results(results):
    return {
        "tests": json.loads((results / TESTS_FILE).read_text()),
        "calibration": json.loads((results / CALIBRATION_FILE).read_text()),
        "data": json.loads((results / SUMMARY_FILE).read_text()),
        "exploratory": json.loads((results / EXPLORATORY_FILE).read_text()),
        "garch": json.loads((results / GARCH_FILE).read_text()),
        "replications": pd.read_csv(results / REPLICATIONS_FILE),
        "validation": pd.read_csv(results / VALIDATION_FILE),
    }


def write_all(results=RESULTS, output=GENERATED):
    inputs = read_results(results)
    config = baseline()

    returns = load_returns()
    first_year = returns.index[0].year
    last_year = returns.index[-1].year

    macro_groups = [
        data_numbers(inputs["data"], first_year, last_year),
        config_numbers(config),
        validation_numbers(inputs["validation"]),
        calibration_numbers(inputs["calibration"]),
        run_numbers(inputs["replications"]),
        hypothesis_numbers(inputs["tests"], inputs["replications"]),
        secondary_numbers(inputs["tests"], inputs["data"], inputs["exploratory"]),
        garch_numbers(inputs["garch"]),
    ]

    files = {
        "numbers": numbers_file(macro_groups),
        "agents": agents_table(config),
        "parameters": parameters_table(config, inputs["calibration"], inputs["garch"]),
        "moments": moments_table(inputs["calibration"], inputs["replications"], inputs["data"]),
        "tests": tests_table(inputs["tests"], inputs["garch"]),
        "sensitivity": sensitivity_table(inputs["tests"], config),
    }

    output.mkdir(parents=True, exist_ok=True)

    for name, text in files.items():
        (output / f"{name}.tex").write_text(text)


if __name__ == "__main__":
    write_all()

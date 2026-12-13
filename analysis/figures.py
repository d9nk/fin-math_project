import json
from string import ascii_lowercase

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter
from scipy import stats

from analysis.calibration import GRID_PARAMETERS
from analysis.experiments import (COST_BASIS_POINTS, COSTS_OFF, PATHS_FOLDER, REPLICATIONS_FILE, WRITE_COSTS_OFF, configuration)
from analysis.exploratory import EXPLORATORY_FILE
from analysis.garch import GARCH_FILE
from analysis.report_numbers import PERCENTILES, SPECULATOR_PARAMETERS
from analysis.statistics import (TESTS_FILE, complete_worlds, contrast, mean_and_interval, paired_differences, within_worlds, world_table)
from analysis.stylized_facts import (ACF_LAGS, VIX_HORIZON_DAYS, autocorrelation, forward_realised_variance, load_returns, load_vix)
from analysis.validation import (CHANGE_OF_THE_GAP, GAP, SIDE_NAMES, VALIDATION_FILE, WORLD_NAMES, known_answer_checks)
from config import CALIBRATION_FILE, RESULTS, ROOT, Config
from model.black_scholes import bs_gamma
from model.garch import garch_variances
from model.option_book import INTEREST_RATE
from model.simulation import analysed_auction_days, issue_variances

FIGURE_FOLDER = ROOT / "report" / "figures"
FULL_WIDTH = 6.3
BLUE = "#257de0"
ORANGE = "#f47230"
NEAR_BLACK = "#191919"
GREY = "#666666"
LIGHT_GREY = "#efefef"


STYLE = {
    "figure.figsize": (FULL_WIDTH, 2.6),
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY,
    "axes.labelcolor": NEAR_BLACK,
    "axes.titlesize": 8.5,
    "axes.titlelocation": "left",
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e1e1e1",
    "grid.linewidth": 0.5,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "text.color": NEAR_BLACK,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "errorbar.capsize": 2,
    "legend.frameon": False,
}


IMPACT_ON_LINE = {"color": BLUE, "linestyle": "-"}
IMPACT_OFF_LINE = {"color": ORANGE, "linestyle": "--"}
IMPACT_ON_POINTS = {**IMPACT_ON_LINE, "marker": "o"}
IMPACT_OFF_POINTS = {**IMPACT_OFF_LINE, "marker": "s", "markerfacecolor": "white"}
IMPACT_ON_BAR = {"color": BLUE}
IMPACT_OFF_BAR = {"facecolor": "white", "edgecolor": ORANGE, "linewidth": 1.2}
DATA_LINE = {"color": NEAR_BLACK, "linestyle": "-"}
REFERENCE = {"color": GREY, "linestyle": "--", "linewidth": 1}
SECOND_REFERENCE = {**REFERENCE, "linestyle": ":"}
PREDICTED_RANGE = {"facecolor": to_rgba(GREY, 0.15), "edgecolor": GREY, "linestyle": "--", "linewidth": 1}
THIN_LINE = {"color": GREY, "linewidth": 0.6}
GRID_MARKERS = "osD^v"
DAYS_LEFT = 5
GARCH_PERIOD = slice("2019-07", "2021-06")

matplotlib.rcParams.update(STYLE)


def load_tests(results):
    return json.loads((results / TESTS_FILE).read_text())


def load_replications(results):
    return pd.read_csv(results / REPLICATIONS_FILE)


def load_path(results, name):
    return pd.read_csv(results / PATHS_FOLDER / f"{name}.csv")


def estimates_and_intervals(rows, estimate="mean"):
    return [100 * np.array([row[key] for row in rows]) for key in (estimate, "ci_low", "ci_high")]


def draw_intervals(axes, positions, estimates, lows, highs, style, label=None, horizontal=False):
    positions, estimates, lows, highs = (np.atleast_1d(values) for values in (positions, estimates, lows, highs))
    errors = [estimates - lows, highs - estimates]


    if horizontal:
        return axes.errorbar(estimates, positions, xerr=errors, elinewidth=1, capthick=1, label=label, **style)
    

    return axes.errorbar(positions, estimates, yerr=errors, elinewidth=1, capthick=1, label=label, **style)


def draw_smallest_effect(axes, smallest_effect, horizontal=False):
    span, line = (axes.axvspan, axes.axvline) if horizontal else (axes.axhspan, axes.axhline)
    line(0, **THIN_LINE)


    return span(-100 * smallest_effect, 100 * smallest_effect, color=LIGHT_GREY, linewidth=0, zorder=0,
                label="smallest effect of interest")


def plain_log_ticks(axis):

    axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(FormatStrFormatter("%g"))
    axis.set_minor_formatter(NullFormatter())


def label_panels(*panels):
    for letter, axes in zip(ascii_lowercase, panels):
        axes.set_title(f"({letter})")


def save(figure, output, name):

    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(figure)


def survival(values):
    standardised = np.sort(np.abs(values) / np.std(values, ddof=1))
    shares = np.arange(len(standardised), 0, -1) / len(standardised)

    return standardised, shares


def check_label(check):
    market = f"{WORLD_NAMES[check['world']]}, {SIDE_NAMES[check['side']]}"


    if check["quantity"] == GAP:
        return f"{market}: gap"
    return f"{market}: cost effect, {check['cost']} bp"


def strikes(log):
    return log.price.where(log.implied_variance.notna()).ffill()


def cycle_amplification(replications, days):
    rows = []


    for day in range(days):
        variances = world_table(replications, f"cycle_variance_{day}")
        (impact_on, impact_off), _ = complete_worlds(variances["base"], variances["no_impact"])
        rows.append(mean_and_interval(impact_on / impact_off - 1))

    return rows


def distance_profile(rows, parameter):
    return pd.DataFrame(rows).groupby(parameter)["distance"].min()


def vix_against_realised(output=FIGURE_FOLDER):
    vix = load_vix()
    realised = forward_realised_variance(load_returns().reindex(vix.index), VIX_HORIZON_DAYS)
    starts = np.arange(0, len(vix), VIX_HORIZON_DAYS)

    figure, axes = plt.subplots(figsize=(FULL_WIDTH, 1.9), layout="constrained")


    axes.plot(vix.index[starts], 100 * vix.to_numpy()[starts], color=BLUE, label=f"VIX at the start of a {VIX_HORIZON_DAYS}-day period")
    
    axes.plot(vix.index[starts], 100 * np.sqrt(realised[starts]), **DATA_LINE, label="realised volatility over the period")
    axes.set_ylabel("volatility, per cent a year")

    figure.legend(loc="outside upper center", ncols=2)
    save(figure, output, "vix_against_realised")


def validation_worlds(results=RESULTS, output=FIGURE_FOLDER):
    checks = known_answer_checks(pd.read_csv(results / VALIDATION_FILE))
    gaps = [check for check in checks if check["quantity"] == GAP]
    cost_effects = [check for check in checks if check["quantity"] == CHANGE_OF_THE_GAP]


    shown = gaps + cost_effects

    means, lows, highs = estimates_and_intervals([mean_and_interval((check["measured"] - check["known"]).to_numpy()) for check in shown])

    order = np.arange(len(shown))
    positions = order + 0.5 * (order >= len(gaps))

    figure, axes = plt.subplots(layout="constrained")
    draw_intervals(axes, positions, means, lows, highs, {**IMPACT_ON_POINTS, "linestyle": "none"}, horizontal=True)
    axes.axvline(0, **THIN_LINE)

    axes.set_yticks(positions, [check_label(check) for check in shown])
    axes.invert_yaxis()
    axes.grid(False, axis="y")
    axes.grid(True, axis="x")
    axes.set_xlabel("measured minus known answer, percentage points of variance")

    save(figure, output, "validation_worlds")


def market_diagram(output=FIGURE_FOLDER):
    config = Config()
    figure, axes = plt.subplots(figsize=(FULL_WIDTH, 1.3), layout="constrained")

    boxes = ((0.09, f"{config.speculators} speculators\nfundamentalists\nand chartists"),
             (0.36, "stock market\none price a day"),
             (0.66, f"{config.dealers} option dealers\nBlack-Scholes price\nand delta"),
             (0.955, f"{config.end_users} end-users\nbuy one-month\noptions"))

    for centre, label in boxes:
        axes.text(centre, 0.5, label, ha="center", va="center", linespacing=1.4,
                  bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": GREY})

    arrows = ((0.185, 0.27, 0.5, NEAR_BLACK, "orders", 0.6),
              (0.45, 0.55, 0.66, NEAR_BLACK, "price", 0.76),
              (0.55, 0.45, 0.34, BLUE, "orders of the hedge\nswitched on or off", 0.02),
              (0.77, 0.868, 0.5, NEAR_BLACK, "options", 0.6))

    for tail, head, height, color, label, label_height in arrows:
        axes.annotate("", xy=(head, height), xytext=(tail, height), arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.4})
        axes.text((tail + head) / 2, label_height, label, ha="center", color=color)

    axes.set_xlim(-0.01, 1.04)
    axes.set_ylim(0, 0.87)
    axes.axis("off")
    save(figure, output, "market_diagram")


def price_response(config, side, prices, strikes, days_left, lots):
    years = days_left / config.days_per_year
    gammas = bs_gamma(prices[:, None], strikes, INTEREST_RATE, config.reference_volatility, years)
    feedback_ratio = side * config.contract_multiplier * prices * (gammas @ lots) / config.depth

    return 1 / (1 - feedback_ratio)


def hedging_and_gamma(results=RESULTS, output=FIGURE_FOLDER):
    config, daily = configuration("base"), configuration("daily")
    prices = np.linspace(92, 108, 161)

    one_strike, one_expiry = np.array([100.0]), np.array([DAYS_LEFT])
    book = np.array([config.open_interest])

    live_days = np.arange(1, config.option_days)
    closes = load_path(results, "daily").price.to_numpy()[:daily.burn_in]

    strikes = closes[live_days - config.option_days - 1]
    strikes = 100 * strikes / strikes[live_days == DAYS_LEFT]
    lots = np.full(len(live_days), daily.lots_per_issue)

    markets = (("H1: dealers sold,\none expiry date", price_response(config, 1, prices, one_strike, one_expiry, book)),
               ("H2: dealers bought,\none expiry date", price_response(config, -1, prices, one_strike, one_expiry, book)),
               ("H3: dealers sold,\na new issue every day", price_response(config, 1, prices, strikes, live_days, lots)))

    weight = prices ** 2 * bs_gamma(prices, 100, INTEREST_RATE, config.reference_volatility, DAYS_LEFT / config.days_per_year)

    figure, panels = plt.subplots(1, len(markets), sharey=True, figsize=(FULL_WIDTH, 2.2), layout="constrained")

    for axes, (title, response) in zip(panels, markets):
        shape = axes.fill_between(prices, 0.86, 0.86 + 0.2 * weight / weight.max(), color="#d9d9d9", linewidth=0,
                                  label="weight of a move in the dealer's profit: gamma times the squared price (shape only)")
        line, = axes.plot(prices, response, color=BLUE, linewidth=1.8, label="how far an order moves the price when dealers hedge")

        axes.axhline(1, **THIN_LINE)
        axes.set_title(title)
        axes.set_xlabel("price of the stock, strike 100")
        axes.grid(False)

    panels[0].set_ylim(0.86, 1.14)
    panels[0].set_ylabel("price move after an order,\n1 = without hedging")
    figure.legend(handles=[line, shape], loc="outside lower center", ncols=1)
    save(figure, output, "hedging_and_gamma")


def stylized_facts(results=RESULTS, output=FIGURE_FOLDER):
    data = load_returns().to_numpy()
    model = load_path(results, "base").log_return.to_numpy()[configuration("base").burn_in:]

    figure, (tail, memory) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.25), layout="constrained")
    handles = []


    for returns, style, label in ((data, DATA_LINE, f"S&P 500, {len(data):,} days"), (model, IMPACT_ON_LINE, f"model, world 0, {len(model):,} days")):


        standardised, shares = survival(returns)
        shown = standardised >= 0.5
        handles += tail.plot(standardised[shown], shares[shown], label=label, **style)

    normal = np.linspace(0.5, stats.norm.isf(0.5 / len(data)), 100)
    handles += tail.plot(normal, 2 * stats.norm.sf(normal), **REFERENCE, label="normal distribution")

    tail.set_xscale("log")
    tail.set_yscale("log")
    plain_log_ticks(tail.xaxis)

    tail.set_xlabel("x, absolute return in standard deviations")
    tail.set_ylabel(r"$P(|r|/s \geq x)$")

    lags = np.arange(1, max(ACF_LAGS) + 1)
    absolute = np.abs(data)
    memory.plot(lags, [autocorrelation(absolute, lag) for lag in lags], **DATA_LINE)

    replications = load_replications(results)
    samples, _ = complete_worlds(*[world_table(replications, f"acf_{lag}")["base"] for lag in ACF_LAGS])
    means = [sample.mean() for sample in samples]
    lows, highs = np.transpose([np.percentile(sample, PERCENTILES) for sample in samples])

    percentiles = f"{PERCENTILES[0]}th to {PERCENTILES[1]}th percentile"
    handles.append(draw_intervals(memory, ACF_LAGS, means, lows, highs, {**IMPACT_ON_POINTS, "linestyle": "none"}, label=f"model, {len(samples[0])} worlds: mean, {percentiles}"))

    memory.set_xlabel("lag, trading days")
    memory.set_ylabel("autocorrelation of |r|")

    figure.legend(handles=handles, loc="outside upper center", ncols=2)
    label_panels(tail, memory)
    save(figure, output, "stylized_facts")


def one_world(results=RESULTS, output=FIGURE_FOLDER):
    config = configuration("base")
    first_auction = analysed_auction_days(config)[0]

    days = np.arange(first_auction, first_auction + 3 * config.option_days + 1)
    on, off = load_path(results, "base"), load_path(results, "no_impact")
    implied, realised = issue_variances(on, config)
    years = np.arange(len(implied)) * config.option_days / config.days_per_year

    figure, (path, volatility) = plt.subplots(1, 2, layout="constrained")

    path.plot(days - first_auction, on.price.to_numpy()[days - 1], **IMPACT_ON_LINE, label="hedging moves the price")
    path.plot(days - first_auction, off.price.to_numpy()[days - 1], **IMPACT_OFF_LINE, label="hedging does not move it")

    for expiry in range(1, 4):
        path.axvline(expiry * config.option_days, **THIN_LINE)

    low, high = path.get_ylim()
    path.set_ylim(low, high + 0.35 * (high - low))

    path.set_xlabel("trading days, vertical lines: expiry dates")
    path.set_ylabel("price of the stock")
    path.legend(loc="upper left")

    volatility.plot(years, 100 * np.sqrt(implied), color=BLUE, label="at which the dealers sold")
    volatility.plot(years, 100 * np.sqrt(realised), **DATA_LINE, label="realised until expiry")

    volatility.set_xlabel("years after the burn-in")
    volatility.set_ylabel("volatility, per cent a year")
    volatility.set_ylim(0, 1.3 * 100 * np.sqrt(max(implied.max(), realised.max())))
    volatility.legend(loc="upper right")

    label_panels(path, volatility)
    save(figure, output, "one_world")


def expiry_cycle(results=RESULTS, output=FIGURE_FOLDER):
    config = configuration("base")
    first_auction = analysed_auction_days(config)[0]

    days = np.arange(first_auction, first_auction + 2 * config.option_days + 1)
    on, off = load_path(results, "base"), load_path(results, "no_impact")


    figure, (path, profile) = plt.subplots(1, 2, layout="constrained")
    path.plot(days - first_auction, on.price.to_numpy()[days - 1], **IMPACT_ON_LINE, label="price, impact on")
    path.plot(days - first_auction, off.price.to_numpy()[days - 1], **IMPACT_OFF_LINE, label="price, impact off")
    path.stairs(strikes(on).to_numpy()[days[:-1] - 1], days - first_auction, baseline=None, color=GREY, linewidth=1, label="strike, impact on")

    path.set_xticks(np.arange(0, 2 * config.option_days + 1, 7))
    path.set_xlabel(f"trading days after the auction of day {first_auction}")
    path.set_ylabel("price")

    rows = cycle_amplification(load_replications(results), config.option_days)
    means, lows, highs = estimates_and_intervals(rows)
    draw_intervals(profile, np.arange(config.option_days), means, lows, highs, {**IMPACT_ON_POINTS, "linestyle": "none"}, label="amplification, 95% interval")

    profile.axhline(100 * load_tests(results)["amplification"]["predicted"], **REFERENCE, label="predicted from the logged ratios")
    exploratory = json.loads((results / EXPLORATORY_FILE).read_text())
    profile.axhline(100 * exploratory["amplification"]["order_weighted"]["mean"], **SECOND_REFERENCE, label="the same, days weighted by squared orders")
    profile.axhline(0, **THIN_LINE)

    profile.set_xticks(np.arange(0, config.option_days, 5))
    profile.set_xlabel("day of the issue cycle\n(0 = auction and expiry day)")
    profile.set_ylabel("variance with impact on\nover impact off,\nminus 1, per cent")



    handles = path.get_legend_handles_labels()[0] + profile.get_legend_handles_labels()[0]
    figure.legend(handles=handles, loc="outside upper center", ncols=2)
    label_panels(path, profile)
    save(figure, output, "expiry_cycle")


def footprint_markets(tests, daily):
    h1, h2, h3 = tests["h1"], tests["h2"], tests["h3"]


    return (
        ("buyers, one\nexpiry date (H1)", "base", "no_impact", h1, "mean_difference",
         (h1["predicted_low"], h1["predicted_high"])),
        ("writers (H2)", "write", "write_no_impact", h2, "hodges_lehmann",
         (h2["predicted_low"], h2["predicted_high"])),
        ("buyers, daily\nissues (H3)", "daily", "daily_no_impact", daily, "mean",
         (h3["predicted_daily_low"], h3["predicted_daily_high"])),
    )


def footprint_test(results=RESULTS, output=FIGURE_FOLDER):
    tests = load_tests(results)

    gaps = world_table(load_replications(results), "gap")
    daily = within_worlds(contrast, gaps["daily"], gaps["daily_no_impact"])

    markets = footprint_markets(tests, daily)
    rng = np.random.default_rng(0)

    figure, axes = plt.subplots(layout="constrained")
    handles = {}


    for position, (_, on, off, result, estimate, (predicted_low, predicted_high)) in enumerate(markets):
        footprints = 100 * paired_differences(*complete_worlds(gaps[on], gaps[off])[0])
        low, high = np.percentile(footprints, [2, 98])

        shown = footprints[(footprints >= low) & (footprints <= high)]
        handles["world footprints"] = axes.scatter(shown, position + rng.uniform(-0.22, 0.22, len(shown)), s=4, color=BLUE, alpha=0.25, linewidths=0)

        means, lows, highs = estimates_and_intervals([result], estimate)
        
        handles["estimate, 95% interval"] = draw_intervals(
            axes, position, means, lows, highs,
            {**IMPACT_ON_POINTS, "linestyle": "none", "markeredgecolor": "white"}, horizontal=True)

        if predicted_low is not None:
            handles["predicted range"] = axes.fill_betweenx(
                [position - 0.32, position + 0.32], 100 * predicted_low, 100 * predicted_high, **PREDICTED_RANGE)

    handles["smallest effect of interest"] = draw_smallest_effect(axes, tests["smallest_effect_of_interest"], horizontal=True)

    axes.set_yticks(range(len(markets)), [market[0] for market in markets])
    axes.invert_yaxis()
    axes.grid(False, axis="y")
    axes.grid(True, axis="x")
    axes.set_xlabel("footprint, percentage points of variance\n(points: worlds between the 2nd and 98th percentiles)")

    figure.legend(list(handles.values()), list(handles), loc="outside lower center", ncols=2)
    save(figure, output, "footprint_test")


def footprint_histograms(results=RESULTS, output=FIGURE_FOLDER):
    tests = load_tests(results)
    gaps = world_table(load_replications(results), "gap")

    markets = (("end-users buy,\none expiry date", "base", "no_impact", tests["h1"]["mean_difference"]),
               ("end-users write,\none expiry date", "write", "write_no_impact", tests["h2"]["hodges_lehmann"]),
               ("end-users buy,\na new issue every day", "daily", "daily_no_impact", tests["h3"]["footprint_daily"]))

    figure, panels = plt.subplots(len(markets), 1, sharex=True, sharey=True, figsize=(FULL_WIDTH, 1.9), layout="constrained")
    bins = np.arange(-15, 15.5, 0.5)

    for axes, (market, impact_on, impact_off, estimate) in zip(panels, markets):
        footprints = 100 * paired_differences(*complete_worlds(gaps[impact_on], gaps[impact_off])[0])

        axes.hist(footprints, bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
        axes.axvline(0, color=NEAR_BLACK, linewidth=1)

        side = 1 if estimate > 0 else -1
        axes.annotate(f"{100 * estimate:+.2f}", (100 * estimate + 3.5 * side, 0.55), xycoords=("data", "axes fraction"),
                      ha="center", fontsize=11)

        axes.text(0.01, 0.95, market, transform=axes.transAxes, va="top")
        axes.set_yticks([0, 40, 80])
        axes.grid(False)

    panels[1].set_ylabel("number of worlds")
    panels[-1].set_xlabel("change of the gap when hedging moves the price, percentage points of variance")

    save(figure, output, "footprint_histograms")


def draw_sensitivity(axes, rows, smallest_effect):
    levels = [row["level"] for row in rows]
    axes.set_ylabel("footprint,\npercentage points of variance")


    return [draw_intervals(axes, levels, *estimates_and_intervals(rows), IMPACT_ON_POINTS, label="footprint, 95% interval"), draw_smallest_effect(axes, smallest_effect)]


def garch_volatility(results=RESULTS, output=FIGURE_FOLDER):
    returns = load_returns()
    estimates = json.loads((results / GARCH_FILE).read_text())["estimates"]
    days_per_year = Config().days_per_year

    variances = pd.Series(garch_variances(returns, **estimates)[:-1], index=returns.index)
    window = returns.rolling(VIX_HORIZON_DAYS).std()

    figure, axes = plt.subplots(layout="constrained")

    axes.plot(100 * np.sqrt(days_per_year) * window[GARCH_PERIOD], color=ORANGE, linestyle="--", label=f"window of the last {VIX_HORIZON_DAYS} days")
    axes.plot(100 * np.sqrt(days_per_year * variances[GARCH_PERIOD]), color=BLUE, label="GARCH(1,1)")

    axes.set_ylabel("volatility of the S&P 500,\nper cent a year")
    axes.legend()
    save(figure, output, "garch_volatility")


def market_size_and_costs(results=RESULTS, output=FIGURE_FOLDER):
    tests = load_tests(results)
    market_size = tests["sensitivity_market_size"]

    figure, (users, cost_rates) = plt.subplots(1, 2, layout="constrained")
    handles = draw_sensitivity(users, market_size, tests["smallest_effect_of_interest"])
    draw_sensitivity(cost_rates, tests["sensitivity_costs"], tests["smallest_effect_of_interest"])

    levels = [row["level"] for row in market_size]

    for key, dashes, label in (("predicted_trailing", (4, 2), "predicted, dealers at trailing volatility"), ("predicted_vix", (1, 1.5), "predicted, dealers at the VIX")):


        predicted = [np.nan if row[key] is None else 100 * row[key] for row in market_size]
        handles += users.plot(levels, predicted, color=GREY, linewidth=1, dashes=dashes, label=label)

    users.set_xticks(levels)
    users.set_xlabel("number of end-users")

    cost_rates.set_xticks(np.arange(0, max(COST_BASIS_POINTS) + 1, 5))
    cost_rates.set_xlabel("cost rate, basis points")

    figure.legend(handles=handles, loc="outside upper center", ncols=2)
    label_panels(users, cost_rates)
    save(figure, output, "market_size_and_costs")


def gap_decomposition(results=RESULTS, output=FIGURE_FOLDER):
    decomposition = load_tests(results)["decomposition"]


    steps = (("break-even\nlevel", "break_even", IMPACT_OFF_BAR, "{:.1f}", "impact off"),
             ("cost of\nhedging", "cost_of_hedging", IMPACT_OFF_BAR, "{:+.1f}", None),
             ("footprint", "footprint", IMPACT_ON_BAR, "{:+.1f}", "impact on"))

    figure, axes = plt.subplots(layout="constrained")
    level = 0.0


    for position, (_, key, style, text, label) in enumerate(steps):
        mean, low, high = (100 * decomposition[key][name] for name in ("mean", "ci_low", "ci_high"))
        axes.bar(position, mean, bottom=level, width=0.6, label=label, **style)
        draw_intervals(axes, position, level + mean, level + low, level + high, {"color": NEAR_BLACK})

        anchor, offset = (level + high, 3) if mean > 0 else (level + low, -3)


        axes.annotate(text.format(mean), (position, anchor), xytext=(0, offset), textcoords="offset points",
                      ha="center", va="bottom" if offset > 0 else "top")

        axes.plot([position + 0.3, position + 0.7], [level + mean] * 2, **THIN_LINE)
        level += mean

    totals = (("model\ngap", 3, decomposition["total"], IMPACT_ON_BAR),
              ("data,\nevery day", 4.6, decomposition["relative_gap"], {"color": NEAR_BLACK}),
              (f"data, every\n{VIX_HORIZON_DAYS} days", 5.6, decomposition["relative_gap_non_overlapping"],
               {"facecolor": "white", "edgecolor": NEAR_BLACK, "linewidth": 1.2}))
    

    for _, position, value, style in totals:
        axes.bar(position, 100 * value, width=0.6, **style)
        axes.annotate(f"{100 * value:.1f}", (position, 100 * value), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")

    axes.set_xticks([*range(len(steps)), *[total[1] for total in totals]], [step[0] for step in steps] + [total[0] for total in totals])
    axes.tick_params(axis="x", length=0)
    axes.axhline(0, **THIN_LINE)

    axes.set_ylabel("gap, percentage points of variance")
    axes.margins(y=0.12)

    axes.legend(loc="upper left")
    save(figure, output, "gap_decomposition")


def calibration_surface(results=RESULTS, output=FIGURE_FOLDER):

    calibration = json.loads((results / CALIBRATION_FILE).read_text())

    final = (f"final estimate, {len(calibration['estimated_parameters'])} parameters: "
             f"{calibration['distance']:.1f}")

    figure, panels = plt.subplots(1, 2, layout="constrained")

    for axes, parameter, other in zip(panels, GRID_PARAMETERS, GRID_PARAMETERS[::-1], strict=True):
        symbol, meaning = SPECULATOR_PARAMETERS[parameter]

        for number, (grid, marker) in enumerate(zip(calibration["grids"], GRID_MARKERS), start=1):
            profile = distance_profile(grid["distances"], parameter)

            axes.plot(profile.index, profile.to_numpy(), color=BLUE, linewidth=0.8, marker=marker, markerfacecolor="white", label=rf"grid {number}, $\pm${100 * grid['half_width']:g}%")

        axes.axhline(calibration["distance"], **REFERENCE)

        axes.annotate(final, (0.02, calibration["distance"]), xycoords=("axes fraction", "data"),
                      xytext=(0, 2), textcoords="offset points", va="bottom")

        axes.set_yscale("log")
        plain_log_ticks(axes.yaxis)
        axes.set_xlabel(f"{meaning} {symbol}")
        axes.set_ylabel(f"smallest distance over\nthe {SPECULATOR_PARAMETERS[other][1]}")

    panels[0].set_xscale("log")
    plain_log_ticks(panels[0].xaxis)

    panels[0].legend(loc="upper left")
    label_panels(*panels)
    save(figure, output, "calibration_surface")


def draw_pass_through(axes, replications, names, leland, reference_slope):
    (gaps, leland_numbers), _ = complete_worlds(world_table(replications, "gap")[names], world_table(replications, "leland_number")[names])
    means, lows, highs = estimates_and_intervals([mean_and_interval(gaps[:, level]) for level in range(len(names))])
    numbers = 100 * leland_numbers.mean(axis=0)
    reach = np.array([numbers[0], numbers.max()])

    axes.plot(reach, means[0] + leland["slope"] * (reach - numbers[0]), color=BLUE, label=f"fitted slope {leland['slope']:.3f}\n({leland['ci_low']:.3f} to {leland['ci_high']:.3f})")
    axes.plot(reach, means[0] + reference_slope * (reach - numbers[0]), **REFERENCE, label=f"slope {reference_slope}")
    draw_intervals(axes, numbers, means, lows, highs, {**IMPACT_OFF_POINTS, "linestyle": "none"})

    costs = axes.secondary_xaxis("top")
    costs.set_xticks(numbers, [str(basis_points) for basis_points in COST_BASIS_POINTS])
    costs.set_xlabel("cost rate, basis points")

    axes.set_xlabel("mean Leland number,\npercentage points of variance")
    axes.set_ylabel("mean gap with impact off,\npercentage points of variance")
    axes.margins(x=0.08, y=0.1)
    axes.legend()


def pass_through_panels(tests):
    return ((COSTS_OFF, tests["leland"], 1), (WRITE_COSTS_OFF, tests["leland_write"], -1))


def leland_pass_through(results=RESULTS, output=FIGURE_FOLDER):

    tests = load_tests(results)
    replications = load_replications(results)

    figure, panels = plt.subplots(1, 2, layout="constrained")

    for axes, (names, leland, reference_slope) in zip(panels, pass_through_panels(tests), strict=True):
        draw_pass_through(axes, replications, names, leland, reference_slope)

    label_panels(*panels)
    save(figure, output, "leland_pass_through")


FIGURE_FUNCTIONS = (vix_against_realised, market_diagram, hedging_and_gamma, validation_worlds, stylized_facts, one_world, expiry_cycle, footprint_test, footprint_histograms, market_size_and_costs, garch_volatility, gap_decomposition, calibration_surface, leland_pass_through)


if __name__ == "__main__":
    for draw in FIGURE_FUNCTIONS:
        draw()

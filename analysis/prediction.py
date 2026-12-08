import numpy as np
import pandas as pd

from analysis.experiments import END_USERS
from analysis.stylized_facts import load_closes, load_returns, load_vix
from config import RESULTS, Config
from data.download import SP500_FILE

PREDICTION_FILE = "prediction.csv"
DEFAULTS = Config()
RATIO_CAP = 0.99


def gamma_factor(spot, strike, vol, days_left, days_per_year=DEFAULTS.days_per_year):
    spread = vol * np.sqrt(days_left / days_per_year)
    d1 = np.log(spot / strike) / spread + spread / 2
    density = np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi)
    return density / spread


def book_profile(prices, trade_vols, issue_every, option_days=DEFAULTS.option_days,
                 reference_volatility=DEFAULTS.reference_volatility):
    steps = len(prices) - 1
    weight = issue_every / option_days
    feedback = np.zeros(steps)
    issues = []

    for issue_day in range(option_days, steps - option_days, issue_every):
        strike, vol = prices[issue_day], trade_vols[issue_day]
        exposure = np.zeros(option_days)
        for age in range(option_days):
            price = prices[issue_day + age]
            days_left = option_days - age
            exposure[age] = price * gamma_factor(price, strike, vol, days_left) / strike
            if days_left > 1:
                feedback[issue_day + age] += weight * gamma_factor(price, strike, vol, days_left - 1)

        issues.append((issue_day, exposure))

    at_the_money = gamma_factor(1.0, 1.0, reference_volatility, option_days)
    return feedback / at_the_money, issues


def predicted_footprint(issues, feedback, squared_returns, strength, sign):
    weighted, plain, dropped = 0.0, 0.0, 0
    for issue_day, exposure in issues:
        expiry_day = issue_day + len(exposure)
        ratio = strength * feedback[issue_day:expiry_day]
        if np.any(sign * ratio >= 1.0):
            dropped += 1
            continue

        amplification = 1.0 / (1.0 - sign * ratio) ** 2
        scale = squared_returns[issue_day + 1:expiry_day + 1].mean()
        weighted += scale * np.sum(exposure * amplification)
        plain += scale * np.sum(exposure) * amplification.mean()

    if plain == 0.0:
        return float("nan"), dropped

    return weighted / plain - 1.0, dropped


def load_history():
    history = pd.DataFrame({
        "price": load_closes(SP500_FILE),
        "squared_return": load_returns() ** 2,
        "vix": load_vix(),
    })

    mean_square = history["squared_return"].rolling(DEFAULTS.option_days).mean()
    history["trailing"] = np.sqrt(DEFAULTS.days_per_year * mean_square)

    return history


def prediction_table():
    history = load_history()
    prices = history["price"].to_numpy()
    squared_returns = history["squared_return"].to_numpy()
    option_days = DEFAULTS.option_days

    rows = []
    for trade_vol in ("trailing", "vix"):
        for issue_every in (option_days, 1):
            feedback, issues = book_profile(prices, history[trade_vol].to_numpy(), issue_every)
            first_issue_day, last_issue_day = issues[0][0], issues[-1][0]
            live_feedback = feedback[first_issue_day:last_issue_day + option_days]

            for end_users in END_USERS:
                strength = DEFAULTS.target_feedback * end_users / DEFAULTS.end_users
                ratio = strength * live_feedback
                capped = np.minimum(ratio, RATIO_CAP)

                short_gamma, dropped = predicted_footprint(issues, feedback, squared_returns, strength, 1.0)
                long_gamma, _ = predicted_footprint(issues, feedback, squared_returns, strength, -1.0)

                rows.append({
                    "trade_vol": trade_vol,
                    "live_issues": option_days // issue_every,
                    "end_users": end_users,
                    "strength": strength,
                    "mean_ratio": ratio.mean(),
                    "max_ratio": ratio.max(),
                    "short_gamma": short_gamma,
                    "long_gamma": long_gamma,
                    "issues_dropped": dropped,
                    "variance_amplification": np.mean(1.0 / (1.0 - capped) ** 2) - 1.0,
                })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = prediction_table()
    table.to_csv(RESULTS / PREDICTION_FILE, index=False)
    print(table.to_string(index=False, float_format="{:.4f}".format))

import json

import numpy as np
import pandas as pd

from config import RESULTS
from data.download import DATA_FOLDER, SP500_FILE, VIX_FILE

SUMMARY_FILE = "data_summary.json"
ACF_LAGS = (1, 5, 10, 25, 50, 100)
HILL_TAIL = 0.05
VIX_HORIZON_DAYS = 21
GAP_RESAMPLES = 10_000


def autocorrelation(values, lag):
    values = np.asarray(values, dtype=float)
    deviations = values - values.mean()
    products = deviations[lag:] * deviations[:len(values) - lag]
    return float(products.sum() / np.sum(deviations ** 2))


def smoothed_acf(values, lag):
    lags = (1, 2) if lag == 1 else (lag - 1, lag, lag + 1)
    return float(np.mean([autocorrelation(values, neighbour) for neighbour in lags]))


def hill_index(values, tail=HILL_TAIL):
    ordered = np.sort(np.abs(np.asarray(values, dtype=float)))[::-1]
    tail_size = int(tail * len(ordered))
    if tail_size == 0 or ordered[tail_size] <= 0:
        return float("nan")
    return float(1.0 / np.mean(np.log(ordered[:tail_size] / ordered[tail_size])))


def excess_kurtosis(values):
    values = np.asarray(values, dtype=float)
    deviations = values - values.mean()
    return float(np.mean(deviations ** 4) / np.mean(deviations ** 2) ** 2 - 3.0)


def leverage_effect(returns):
    returns = np.asarray(returns, dtype=float)

    return float(np.corrcoef(returns[:-1], np.abs(returns[1:]))[0, 1])


def absolute_to_deviation(returns, days=1):
    returns = np.asarray(returns, dtype=float)
    periods = len(returns) // days
    summed = returns[:periods * days].reshape(periods, days).sum(axis=1)
    return float(np.abs(summed).mean() / summed.std(ddof=1))


def return_moments(returns):
    returns = np.asarray(returns, dtype=float)
    absolute = np.abs(returns)

    moments = {
        "mean_abs": float(absolute.mean()),
        "ac1": autocorrelation(returns, 1),
        "hill": hill_index(returns),
    }
    for lag in ACF_LAGS:
        moments[f"acf_{lag}"] = smoothed_acf(absolute, lag)

    return moments


def forward_realised_variance(returns, days, days_per_year=252):
    squared = np.asarray(returns, dtype=float) ** 2
    variance = np.full(len(squared), np.nan)
    for day in range(len(squared) - days):
        variance[day] = days_per_year / days * np.sum(squared[day + 1:day + days + 1])
    return variance


def relative_gap(implied_variance, realised_variance):
    implied = np.asarray(implied_variance, dtype=float)
    realised = np.asarray(realised_variance, dtype=float)
    paired = np.isfinite(implied) & np.isfinite(realised)
    denominator = realised[paired].sum()
    if denominator == 0:
        return float("nan")
    return float(implied[paired].sum() / denominator - 1.0)


def gap_interval(implied_variance, realised_variance, resamples=GAP_RESAMPLES, seed=0):
    rng = np.random.default_rng(seed)
    periods = len(implied_variance)

    gaps = np.empty(resamples)

    for resample in range(resamples):
        drawn = rng.integers(0, periods, periods)
        gaps[resample] = relative_gap(implied_variance[drawn], realised_variance[drawn])

    low, high = np.percentile(gaps, [2.5, 97.5])

    return float(low), float(high)


def load_closes(name):
    return pd.read_csv(DATA_FOLDER / name, parse_dates=["date"], index_col="date")["close"]


def load_returns():
    return np.log(load_closes(SP500_FILE)).diff().dropna().rename("log_return")


def load_vix():
    trading_days = load_closes(SP500_FILE).index
    return (load_closes(VIX_FILE) / 100).reindex(trading_days, method="ffill").rename("vix")


def data_summary():
    returns = load_returns()
    vix = load_vix()

    implied = vix.to_numpy() ** 2
    realised = forward_realised_variance(returns.reindex(vix.index), VIX_HORIZON_DAYS)
    paired = np.isfinite(implied) & np.isfinite(realised)

    period_starts = np.arange(0, len(implied), VIX_HORIZON_DAYS)
    gap_low, gap_high = gap_interval(implied[period_starts], realised[period_starts])

    return {
        "number_of_returns": len(returns),
        "daily_standard_deviation": float(returns.std()),
        "excess_kurtosis": excess_kurtosis(returns),
        "moments": return_moments(100 * returns),
        "mean_vix": float(vix[paired].mean()),
        "mean_forward_realised_volatility": float(np.sqrt(realised[paired]).mean()),
        "relative_gap": relative_gap(implied, realised),
        "relative_gap_non_overlapping": relative_gap(implied[period_starts], realised[period_starts]),
        "relative_gap_low": gap_low,
        "relative_gap_high": gap_high,
        "share_of_days_vix_above_realised": float(np.mean(implied[paired] > realised[paired])),
        "mean_absolute_to_standard_deviation": absolute_to_deviation(returns),
        "mean_absolute_to_standard_deviation_monthly": absolute_to_deviation(returns, VIX_HORIZON_DAYS),
        "leverage_effect": leverage_effect(returns),
    }


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / SUMMARY_FILE).write_text(json.dumps(data_summary(), indent=2, allow_nan=False) + "\n")

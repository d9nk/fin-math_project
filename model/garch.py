import numpy as np

from model.option_market import Dealers


def garch_variances(returns, alpha, beta):
    squared = np.asarray(returns, dtype=float) ** 2
    long_run = squared.mean()

    variances = np.empty(len(squared) + 1)
    variances[0] = long_run

    for day, square in enumerate(squared):
        variances[day + 1] = long_run * (1 - alpha - beta) + alpha * square + beta * variances[day]

    return variances


def garch_forecast(returns, alpha, beta, horizon, days_per_year=252):
    variances = garch_variances(returns, alpha, beta)
    long_run = variances[0]
    next_day = variances[-1]

    persistence = alpha + beta
    weight = (1 - persistence ** horizon) / (horizon * (1 - persistence))

    return days_per_year * (long_run + weight * (next_day - long_run))


class GarchDealers(Dealers):
    def __init__(self, alpha, beta, horizon, *arguments):
        super().__init__(*arguments)

        self.alpha = alpha
        self.beta = beta
        self.horizon = horizon

    def forecasts(self, returns):
        forecast = garch_forecast(returns, self.alpha, self.beta, self.horizon, self.days_per_year)

        return np.full(len(self.windows), forecast)

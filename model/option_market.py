import numpy as np


def historical_variance(returns, windows, days_per_year=252):
    longest = max(windows)


    if len(returns) < longest:
        raise ValueError(f"the longest window needs {longest} returns, got {len(returns)}")
    

    return np.array([days_per_year * np.var(returns[-window:], ddof=1) for window in windows])


def clearing_quote(quotes, side):
    order = np.argsort(side * quotes, kind="stable")
    accepted = order[:len(quotes) // 2]


    trades = np.zeros(len(quotes), dtype=bool)
    trades[accepted] = True


    return float(quotes[accepted[-1]]), trades


class Dealers:
    def __init__(self, count, window_low, window_high, prior_issues, rng, days_per_year=252):
        self.windows = rng.integers(window_low, window_high + 1, size=count)
        self.prior_issues = prior_issues
        self.days_per_year = days_per_year

        self.multiplier = np.ones(count)
        self.wealth = np.zeros(count)
        self.numerator = None
        self.denominator = None

    def forecasts(self, returns):
        return historical_variance(returns, self.windows, self.days_per_year)

    def quotes(self, forecasts):
        return self.multiplier * forecasts

    def learn(self, expiry, side, contract_multiplier):
        forecast = expiry.dealer_forecasts
        break_even = expiry.variance - side * expiry.profit / expiry.exposure

        if self.numerator is None:
            self.numerator = self.prior_issues * expiry.exposure * forecast
            self.denominator = self.prior_issues * expiry.exposure * forecast

        self.numerator += expiry.exposure * break_even
        self.denominator += expiry.exposure * forecast
        self.multiplier = self.numerator / self.denominator

        self.wealth += contract_multiplier * expiry.dealer_lots * expiry.profit


class EndUsers:
    def __init__(self, count, lots_per_user, option_days, issue_every):
        self.lots_per_user = lots_per_user
        self.issue_every = issue_every
        self.live_issues = option_days // issue_every
        self.group = np.arange(count) % self.live_issues
        self.wealth = np.zeros(count)

    def rolling(self, day):
        if day % self.issue_every != 0:
            return np.empty(0, dtype=int)
        issue = day // self.issue_every

        
        return np.flatnonzero(self.group == issue % self.live_issues)

    def settle(self, expiry, side, contract_multiplier):
        self.wealth += contract_multiplier * expiry.user_lots * side * (expiry.payoff - expiry.premium)

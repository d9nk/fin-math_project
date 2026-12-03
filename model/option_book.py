from dataclasses import dataclass

import numpy as np

from model.black_scholes import bs_price, bs_delta, bs_gamma

PEAK_DENSITY = 0.3989423
INTEREST_RATE = 0.0


@dataclass
class Expiry:
    variance: float
    premium: float
    payoff: float
    exposure: float
    profit: float
    weighted_variance: float
    realised_variance: float
    dealer_lots: np.ndarray
    user_lots: np.ndarray
    dealer_forecasts: np.ndarray


class OptionBook:
    def __init__(self, option_days, days_per_year, side, cost_rate):
        if side not in (1, -1):
            raise ValueError(f"side must be 1 or -1, got {side!r}")

        self.option_days = option_days
        self.days_per_year = days_per_year
        self.side = side
        self.cost_rate = cost_rate
        self.dt = 1 / days_per_year
        self.kind = "put" if side == 1 else "call"

        self.strikes = np.empty(0)
        self.variances = np.empty(0)
        self.volatilities = np.empty(0)
        self.premiums = np.empty(0)
        self.days_left = np.empty(0, dtype=int)
        self.lots = np.empty(0)
        self.hedges = np.empty(0)

        self.exposures = np.empty(0)
        self.weighted_squares = np.empty(0)
        self.plain_squares = np.empty(0)
        self.hedge_results = np.empty(0)
        self.costs = np.empty(0)

        self.dealer_lots = np.empty((0, 0))
        self.user_lots = np.empty((0, 0))
        self.dealer_forecasts = np.empty((0, 0))

    def issue(self, price, variance, dealer_lots, user_lots, dealer_forecasts):
        volatility = np.sqrt(variance)
        years = self.option_days / self.days_per_year
        premium = bs_price(price, price, INTEREST_RATE, volatility, years, self.kind)
        hedge = self.side * bs_delta(price, price, INTEREST_RATE, volatility, years, self.kind)

        self.strikes = np.append(self.strikes, price)
        self.variances = np.append(self.variances, variance)
        self.volatilities = np.append(self.volatilities, volatility)
        self.premiums = np.append(self.premiums, premium)

        self.days_left = np.append(self.days_left, self.option_days)
        self.lots = np.append(self.lots, np.sum(dealer_lots))
        self.hedges = np.append(self.hedges, hedge)

        self.exposures = np.append(self.exposures, 0.0)
        self.weighted_squares = np.append(self.weighted_squares, 0.0)
        self.plain_squares = np.append(self.plain_squares, 0.0)

        self.hedge_results = np.append(self.hedge_results, 0.0)
        self.costs = np.append(self.costs, 0.0)

        self.dealer_lots = np.vstack([*self.dealer_lots, dealer_lots])
        self.user_lots = np.vstack([*self.user_lots, user_lots])
        self.dealer_forecasts = np.vstack([*self.dealer_forecasts, dealer_forecasts])

    def hedge_demand(self, price):
        surviving = self.days_left >= 2
        years = (self.days_left[surviving] - 1) / self.days_per_year
        deltas = bs_delta(price, self.strikes[surviving], INTEREST_RATE, self.volatilities[surviving], years, self.kind)


        return np.sum(self.lots[surviving] * (self.side * deltas - self.hedges[surviving]))

    def gamma_exposure(self, price):
        surviving = self.days_left >= 2
        years = (self.days_left[surviving] - 1) / self.days_per_year
        gammas = bs_gamma(price, self.strikes[surviving], INTEREST_RATE, self.volatilities[surviving], years)


        return np.sum(self.side * self.lots[surviving] * gammas * price)

    def gamma_bound(self):
        surviving = self.days_left >= 2
        years = (self.days_left[surviving] - 1) / self.days_per_year


        return np.sum(self.lots[surviving] * PEAK_DENSITY / (self.volatilities[surviving] * np.sqrt(years)))
    


    def advance(self, old_price, new_price):
        squared_return = np.log(new_price / old_price) ** 2
        years = self.days_left / self.days_per_year
        weights = 0.5 * bs_gamma(old_price, self.strikes, INTEREST_RATE, self.volatilities, years) * old_price ** 2

        self.exposures += weights * self.dt
        self.weighted_squares += weights * squared_return


        self.plain_squares += squared_return
        self.hedge_results += self.hedges * (new_price - old_price)

        self.days_left -= 1
        expired = self.days_left == 0
        expiries = [self.settle(index, new_price) for index in np.flatnonzero(expired)]


        self.keep(~expired)
        self.rebalance(new_price)

        return expiries

    def settle(self, index, price):
        payoff = self.payoff(self.strikes[index], price)
        profit = self.side * (self.premiums[index] - payoff) + self.hedge_results[index] - self.costs[index]

        return Expiry(
            variance=self.variances[index],
            premium=self.premiums[index],
            payoff=payoff,
            exposure=self.exposures[index],
            profit=profit,
            weighted_variance=self.weighted_squares[index] / self.exposures[index],
            realised_variance=self.days_per_year / self.option_days * self.plain_squares[index],
            dealer_lots=self.dealer_lots[index].copy(),
            user_lots=self.user_lots[index].copy(),
            dealer_forecasts=self.dealer_forecasts[index].copy(),
        )

    def payoff(self, strike, price):

        if self.kind == "put":
            return max(strike - price, 0.0)
        

        return max(price - strike, 0.0)

    def keep(self, alive):
        self.strikes = self.strikes[alive]
        self.variances = self.variances[alive]
        self.volatilities = self.volatilities[alive]
        self.premiums = self.premiums[alive]

        self.days_left = self.days_left[alive]
        self.lots = self.lots[alive]
        self.hedges = self.hedges[alive]

        self.exposures = self.exposures[alive]
        self.weighted_squares = self.weighted_squares[alive]
        self.plain_squares = self.plain_squares[alive]
        self.hedge_results = self.hedge_results[alive]
        self.costs = self.costs[alive]

        self.dealer_lots = self.dealer_lots[alive]
        self.user_lots = self.user_lots[alive]
        self.dealer_forecasts = self.dealer_forecasts[alive]

    def rebalance(self, price):
        years = self.days_left / self.days_per_year
        targets = self.side * bs_delta(price, self.strikes, INTEREST_RATE, self.volatilities, years, self.kind)

        
        self.costs += self.cost_rate * np.abs(targets - self.hedges) * price
        self.hedges = targets

    @property
    def open_lots(self):
        return np.sum(self.lots)

    @property
    def hedge_position(self):
        return np.sum(self.lots * self.hedges)

    def stock_positions(self):
        return self.hedges @ self.dealer_lots

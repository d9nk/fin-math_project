import numpy as np
from scipy.special import expit


class Speculators:
    def __init__(self, config, rng):
        self.config = config
        self.rng = rng
        self.fundamental_log_price = np.log(config.start_price)

        self.first_switcher = config.committed_fundamentalists + config.committed_chartists
        self.fundamentalist = np.zeros(config.speculators, dtype=bool)
        self.fundamentalist[:config.committed_fundamentalists] = True
        self.fundamentalist[self.first_switcher:] = rng.random(config.switchers) < 0.5

        self.position = np.zeros(config.speculators)
        self.cash = np.zeros(config.speculators)
        self.noise = (0.0, 0.0)

    @property
    def fundamentalist_share(self):
        return self.fundamentalist.mean()

    def orders(self, log_price, previous_log_price):
        config = self.config
        noise_fundamentalist = self.rng.normal(0.0, config.fundamentalist_noise)
        noise_chartist = self.rng.normal(0.0, config.chartist_noise)
        self.noise = (noise_fundamentalist, noise_chartist)

        mispricing = self.fundamental_log_price - log_price
        last_return = log_price - previous_log_price
        fundamentalist_order = config.fundamentalist_strength * mispricing + noise_fundamentalist
        chartist_order = config.chartist_strength * last_return + noise_chartist

        return np.where(self.fundamentalist, fundamentalist_order, chartist_order)

    def choose_rules(self, log_price):
        config = self.config
        index = (
            config.predisposition
            + config.herding * (2 * self.fundamentalist_share - 1)
            + config.misalignment * (log_price - self.fundamental_log_price) ** 2
        )

        probability = expit(config.choice_intensity * index)
        self.fundamentalist[self.first_switcher:] = self.rng.random(config.switchers) < probability

    def settle(self, orders, price):
        self.position += orders
        self.cash -= orders * price

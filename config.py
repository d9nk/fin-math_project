import json
from dataclasses import dataclass, fields, replace
from math import exp, pi, sqrt
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
CALIBRATION_FILE = "calibration.json"


@dataclass(frozen=True)
class Config:
    steps: int = 3780
    burn_in: int = 1260
    market_open: int = 63
    days_per_year: int = 252
    start_price: float = 100.0

    committed_fundamentalists: int = 30
    committed_chartists: int = 30
    switchers: int = 150
    end_users: int = 42
    dealers: int = 48

    price_impact: float = 0.01
    fundamentalist_strength: float = 0.12
    chartist_strength: float = 1.50
    predisposition: float = -0.327
    herding: float = 1.79
    misalignment: float = 18.43
    choice_intensity: float = 1.0
    fundamentalist_noise: float = 0.758
    chartist_noise: float = 2.087

    option_days: int = 21
    issue_every: int = 21
    end_user_side: str = "buy"
    lots_per_user: int = 24
    window_low: int = 10
    window_high: int = 60
    prior_issues: int = 1
    cost_rate: float = 0.0001

    hedging_pressure: float = 1.0
    target_feedback: float = 0.05
    reference_open_interest: int = 1008
    reference_volatility: float = 0.194

    dealer_forecast: str = "window"
    garch_alpha: float = 0.0
    garch_beta: float = 0.0

    def __post_init__(self):
        if self.end_user_side not in ("buy", "write"):
            raise ValueError(f"end_user_side must be 'buy' or 'write', got {self.end_user_side!r}")
        if self.option_days % self.issue_every != 0:
            raise ValueError("issue_every must divide option_days")
        if self.market_open < self.window_high:
            raise ValueError("market_open must leave room for the longest forecast window")
        if self.open_interest % self.live_issues != 0 or (2 * self.lots_per_issue) % self.dealers != 0:
            raise ValueError("the lots of an issue must divide evenly among half of the dealers")

        if self.dealer_forecast not in ("window", "garch"):
            raise ValueError(f"dealer_forecast must be 'window' or 'garch', got {self.dealer_forecast!r}")
        if min(self.garch_alpha, self.garch_beta) < 0 or self.garch_alpha + self.garch_beta >= 1:
            raise ValueError("garch_alpha and garch_beta must be non-negative and sum to less than one")

    @property
    def speculators(self):
        return self.committed_fundamentalists + self.committed_chartists + self.switchers

    @property
    def agents(self):
        return self.speculators + self.end_users + self.dealers

    @property
    def depth(self):
        return self.speculators / self.price_impact

    @property
    def dt(self):
        return 1.0 / self.days_per_year

    @property
    def side(self):
        return 1 if self.end_user_side == "buy" else -1

    @property
    def open_interest(self):
        return self.end_users * self.lots_per_user

    @property
    def live_issues(self):
        return self.option_days // self.issue_every

    @property
    def lots_per_issue(self):
        return self.open_interest // self.live_issues

    @property
    def lots_per_dealer(self):
        return 2 * self.lots_per_issue // self.dealers

    @property
    def contract_multiplier(self):
        spread = self.reference_volatility * sqrt(self.option_days / self.days_per_year)
        at_the_money = exp(-0.5 * (0.5 * spread) ** 2) / sqrt(2 * pi) / spread
        return self.target_feedback * self.depth / (self.reference_open_interest * at_the_money)


def baseline():
    calibration_file = RESULTS / CALIBRATION_FILE

    if not calibration_file.exists():
        raise FileNotFoundError(f"{calibration_file} is missing: run make calibrate first")

    estimates = json.loads(calibration_file.read_text())["estimates"]
    unknown = set(estimates) - {field.name for field in fields(Config)}
    
    if unknown:
        raise ValueError(f"calibration file has unknown parameters: {sorted(unknown)}")

    return replace(Config(), **estimates)

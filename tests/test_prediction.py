import numpy as np
import pytest

from analysis.prediction import book_profile, gamma_factor, predicted_footprint
from model.black_scholes import bs_gamma


def test_gamma_factor_matches_dollar_gamma():
    for spot in (90.0, 100.0, 110.0):
        for days_left in (1, 10, 21):
            expected = bs_gamma(spot, 100.0, 0.0, 0.2, days_left / 252) * spot
            assert gamma_factor(spot, 100.0, 0.2, days_left) == pytest.approx(expected, rel=1e-12)


def test_book_profile_single_issue_shape_and_expiry_day():
    prices = np.full(100, 100.0)
    vols = np.full(100, 0.2)
    feedback, issues = book_profile(prices, vols, issue_every=21, option_days=21, reference_volatility=0.2)

    assert len(feedback) == 99
    assert [day for day, _ in issues] == [21, 42, 63]
    # On the last day of an issue (days_left == 1), no rehedging feedback enters clearing.
    for issue_day, exposure in issues:
        assert len(exposure) == 21
        assert feedback[issue_day + 20] == 0.0
        assert feedback[issue_day] == pytest.approx(
            gamma_factor(100.0, 100.0, 0.2, 20) / gamma_factor(100.0, 100.0, 0.2, 21),
            rel=1e-12,
        )


def test_daily_issues_smooth_the_peak_feedback():
    prices = np.full(120, 100.0)
    vols = np.full(120, 0.2)
    single_fb, _ = book_profile(prices, vols, issue_every=21, option_days=21, reference_volatility=0.2)
    daily_fb, daily_issues = book_profile(prices, vols, issue_every=1, option_days=21, reference_volatility=0.2)

    assert len(daily_issues) == 120 - 1 - 21 - 21
    assert daily_fb.max() < single_fb.max()


def test_predicted_footprint_sign_and_zero_strength():
    prices = np.full(120, 100.0)
    vols = np.full(120, 0.2)
    squared_returns = np.full(120, 0.0001)
    feedback, issues = book_profile(prices, vols, issue_every=21, option_days=21, reference_volatility=0.2)

    zero_fp, dropped = predicted_footprint(issues, feedback, squared_returns, strength=0.0, sign=1.0)
    short_fp, short_dropped = predicted_footprint(issues, feedback, squared_returns, strength=0.05, sign=1.0)
    long_fp, long_dropped = predicted_footprint(issues, feedback, squared_returns, strength=0.05, sign=-1.0)

    assert zero_fp == pytest.approx(0.0, abs=1e-12) and dropped == 0
    assert short_fp > 0 and short_dropped == 0
    assert long_fp < 0 and long_dropped == 0


def test_predicted_footprint_drops_unstable_issues_and_handles_all_dropped():
    prices = np.full(100, 100.0)
    vols = np.full(100, 0.2)
    squared_returns = np.full(100, 0.0001)
    feedback, issues = book_profile(prices, vols, issue_every=21, option_days=21, reference_volatility=0.2)

    value, dropped = predicted_footprint(issues, feedback, squared_returns, strength=10.0, sign=1.0)
    assert np.isnan(value) and dropped == len(issues)

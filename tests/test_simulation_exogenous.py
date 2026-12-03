from dataclasses import replace

import numpy as np
import pytest

from analysis.stylized_facts import forward_realised_variance
from analysis.validation import gbm_path
from config import Config
from model.simulation import simulate, summarise

SHORT = Config(steps=630, burn_in=210)


def test_single_expiry_date_structure():
    log = simulate(SHORT, 1, prices=gbm_path(630, 0.194, 1))
    assert len(log) == 630
    assert log.implied_variance.notna().sum() == (630 - 63) // 21 + 1
    assert log.implied_variance.iloc[:61].isna().all()
    assert (log.open_lots.iloc[SHORT.burn_in:] == 1008).all()


def test_daily_issue_structure():
    log = simulate(replace(SHORT, issue_every=1), 1, prices=gbm_path(630, 0.194, 1))


    assert (log.issue_lots.iloc[SHORT.burn_in:] == 48).all()
    assert (log.open_lots.iloc[SHORT.burn_in:] == 1008).all()


def test_gap_pairs_each_issue_with_its_own_life():


    log = simulate(SHORT, 2, prices=gbm_path(630, 0.194, 2))
    summary = summarise(log, SHORT)

    realised = forward_realised_variance(log.log_return.values, 21)
    days = [d for d in range(SHORT.burn_in, SHORT.steps - 20, 21) if (d - SHORT.market_open) % 21 == 0]
    implied = log.implied_variance.values
    expected = sum(implied[d - 1] for d in days) / sum(realised[d - 1] for d in days) - 1

    assert summary["issues"] == len(days) == 20
    assert summary["gap"] == pytest.approx(expected, rel=1e-12)


def test_same_seed_same_log():
    path = gbm_path(630, 0.194, 5)
    assert simulate(SHORT, 7, prices=path).equals(simulate(SHORT, 7, prices=path))


def test_summary_is_finite():
    summary = summarise(simulate(SHORT, 3, prices=gbm_path(630, 0.194, 3)), SHORT)

    
    assert all(np.isfinite(summary[key]) for key in ("gap", "dealer_edge", "leland_number", "path_premium"))
    assert abs(summary["gap"]) < 0.5

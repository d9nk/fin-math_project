import json
from dataclasses import replace

import pytest

from config import CALIBRATION_FILE, Config, baseline


def test_population_meets_the_minimum_scale():
    c = Config()
    assert c.agents == 300
    assert c.speculators == 210

    for count in (c.committed_fundamentalists, c.committed_chartists, c.end_users, c.dealers):
        assert count / c.agents >= 0.10

    assert c.steps - c.burn_in >= 1000


def test_depth_and_contract_multiplier():
    c = Config()
    assert c.depth == 21000.0
    assert abs(c.contract_multiplier - 0.14629) < 0.0003
    assert c.side == 1 and replace(c, end_user_side="write").side == -1


def test_issue_structure():
    single = Config()
    assert (single.live_issues, single.lots_per_issue, single.lots_per_dealer) == (1, 1008, 42)

    daily = replace(single, issue_every=1)
    assert (daily.live_issues, daily.lots_per_issue, daily.lots_per_dealer) == (21, 48, 2)
    assert single.open_interest == daily.open_interest == 1008


def test_more_end_users_mean_a_larger_book_at_the_same_lot_size():
    c = Config()
    large = replace(c, end_users=84)
    assert large.contract_multiplier == c.contract_multiplier
    assert (large.lots_per_issue, large.lots_per_dealer, large.agents) == (2016, 84, 342)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        Config(end_user_side="sell")
    with pytest.raises(ValueError):
        Config(issue_every=4)
    with pytest.raises(ValueError):
        Config(market_open=30)


def test_baseline_takes_the_calibrated_estimates(monkeypatch, tmp_path):
    monkeypatch.setattr("config.RESULTS", tmp_path)
    (tmp_path / CALIBRATION_FILE).write_text(json.dumps({"estimates": {"chartist_noise": 3.5}}))
    assert baseline() == replace(Config(), chartist_noise=3.5)

    (tmp_path / CALIBRATION_FILE).write_text(json.dumps({"estimates": {"unknown": 1.0}}))
    with pytest.raises(ValueError, match="unknown"):
        baseline()


def test_baseline_needs_the_calibration_file(monkeypatch, tmp_path):
    monkeypatch.setattr("config.RESULTS", tmp_path)

    
    with pytest.raises(FileNotFoundError, match="make calibrate"):
        baseline()

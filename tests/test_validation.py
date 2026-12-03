import numpy as np
import pandas as pd
import pytest

from analysis.validation import check_table, gbm_path, known_answer_checks, run_worlds


def test_gbm_path_has_the_volatility_it_is_given():
    prices = gbm_path(100000, 0.2, 0)
    returns = np.diff(np.log(prices))


    assert prices[0] == 100.0 and len(prices) == 100001
    assert np.std(returns, ddof=1) * np.sqrt(252) == pytest.approx(0.2, rel=0.01)


def test_the_worlds_refuse_to_override_what_they_set_themselves():
    for field, value in (("end_user_side", "write"), ("cost_rate", 0.001)):
        with pytest.raises(ValueError, match=field):
            run_worlds(1, **{field: value})


def world_runs(world, side, cost_rate, gaps, leland_numbers=(0.0, 0.0), reference_gaps=(0.0, 0.0)):

    return [{"world": world, "side": side, "cost_rate": cost_rate, "replication": replication, "gap": gap,
             "leland_number": leland_number, "dealer_edge": 0.0002 * replication,
             "mean_implied_volatility": 0.18 + 0.01 * replication, "reference_volatility": 0.19,
             "reference_gap": reference_gap}
            for replication, gap, leland_number, reference_gap
            in zip((0, 1), gaps, leland_numbers, reference_gaps, strict=True)]


def two_replications():
    free = [
        *world_runs("gbm", "buy", 0.0, (0.01, 0.02), reference_gaps=(0.005, 0.01)),
        *world_runs("gbm", "write", 0.0, (0.03, 0.01)),
        *world_runs("heston", "buy", 0.0, (-0.01, -0.02), reference_gaps=(-0.02, -0.02)),
    ]


    costly = [
        *world_runs("gbm", "buy", 0.0005, (0.07, 0.09), leland_numbers=(0.065, 0.07)),
        *world_runs("gbm", "buy", 0.002, (0.26, 0.29), leland_numbers=(0.26, 0.26)),
        *world_runs("gbm", "write", 0.0005, (-0.03, -0.05), leland_numbers=(0.065, 0.07)),
        *world_runs("gbm", "write", 0.002, (-0.22, -0.24), leland_numbers=(0.26, 0.25)),
    ]

    return pd.DataFrame(free + costly[::-1])


def test_checks_subtract_the_known_answer():
    checks = known_answer_checks(two_replications())

    expected = [
        ("gbm", "buy", 0, "gap", [0.005, 0.01]),
        ("gbm", "buy", 0, "dealers' profit", [0.0, 0.0002]),
        ("gbm", "buy", 5, "change of the gap", [-0.005, 0.0]),
        ("gbm", "buy", 20, "change of the gap", [-0.01, 0.01]),
        ("gbm", "write", 0, "gap", [0.03, 0.01]),
        ("gbm", "write", 0, "dealers' profit", [0.0, 0.0002]),
        ("gbm", "write", 5, "change of the gap", [0.005, 0.01]),
        ("gbm", "write", 20, "change of the gap", [0.01, 0.0]),
        ("heston", "buy", 0, "gap", [0.01, 0.0]),
        ("heston", "buy", 0, "implied volatility", [-0.01, 0.0]),
    ]

    assert len(checks) == len(expected)

    for check, (world, side, cost, quantity, differences) in zip(checks, expected):
        assert (check["world"], check["side"], check["cost"], check["quantity"]) == (world, side, cost, quantity)
        assert list(check["measured"].index) == list(check["known"].index) == [0, 1]
        assert (check["measured"] - check["known"]).tolist() == pytest.approx(differences)


def test_cost_effect_has_the_sign_of_the_side():
    checks = known_answer_checks(two_replications())
    buy, write = checks[2], checks[6]

    assert buy["known"].tolist() == [0.065, 0.07] and write["known"].tolist() == [-0.065, -0.07]
    assert buy["leland_ratio"] == pytest.approx(0.065 / 0.0675)
    assert write["leland_ratio"] == pytest.approx(-0.06 / 0.0675)
    assert buy["leland_ratio_error"] == pytest.approx(0.005 / 0.0675)
    assert all("leland_ratio" not in check for check in checks if check["cost"] == 0)


def test_check_table_gives_means_and_errors():
    table = check_table(two_replications()).set_index(["world", "side", "cost", "quantity"])
    gap = table.loc[("gbm", "buy", 0, "gap")]
    cost_effect = table.loc[("gbm", "buy", 5, "change of the gap")]

    assert (gap.mean_measured, gap.mean_known, gap.difference) == pytest.approx((0.015, 0.0075, 0.0075))
    assert gap.standard_error == pytest.approx(0.0025)
    assert np.isnan(gap.leland_ratio)

    assert (cost_effect.mean_measured, cost_effect.mean_known) == pytest.approx((0.065, 0.0675))
    assert cost_effect.leland_ratio == pytest.approx(0.065 / 0.0675)

    assert len(table) == 10
    assert list(table.columns) == ["mean_measured", "mean_known", "difference", "standard_error", "leland_ratio", "leland_ratio_error"]

import pytest

from data.download import parse_yahoo_chart, parse_cboe_history


def test_parsers_reject_empty_payloads():
    with pytest.raises(ValueError):
        parse_yahoo_chart({"chart": {"result": [{"timestamp": [], "indicators": {"quote": [{"close": []}]}}]}})
    with pytest.raises(ValueError):
        parse_cboe_history("DATE,OPEN,HIGH,LOW,CLOSE\n")


def test_cboe_dates_are_month_first():
    table = parse_cboe_history("DATE,OPEN,HIGH,LOW,CLOSE\n01/03/2000,24.36,26.15,23.98,24.21\n")
    assert str(table.date.iloc[0].date()) == "2000-01-03" and table.close.iloc[0] == 24.21


def test_yahoo_error_body_is_rejected():
    with pytest.raises(ValueError):
        parse_yahoo_chart({"chart": {"result": None, "error": {"code": "Not Found"}}})


def test_unsorted_dates_are_rejected():
    rows = "01/04/2000,24.36,26.15,23.98,24.21\n01/03/2000,27.01,27.18,24.80,27.01\n"
    with pytest.raises(ValueError):
        parse_cboe_history("DATE,OPEN,HIGH,LOW,CLOSE\n" + rows)


def test_yahoo_mismatched_lengths_are_rejected():
    payload = {"chart": {"result": [{"timestamp": [946910400, 946996800], "indicators": {"quote": [{"close": [1455.22]}]}}]}}
    with pytest.raises(ValueError, match="timestamps"):
        parse_yahoo_chart(payload)

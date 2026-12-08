import json
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC"
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
FIRST_DAY = "2000-01-03"
LAST_DAY = "2025-12-31"
USER_AGENT = "Mozilla/5.0"
TIMEOUT_SECONDS = 60
DATA_FOLDER = Path(__file__).parent
SP500_FILE = "sp500.csv"
VIX_FILE = "vix.csv"


def fetch(url):
    request = Request(url, headers={"User-Agent": USER_AGENT})

    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read().decode("utf-8")


def closes_table(dates, closes):
    table = pd.DataFrame({"date": dates, "close": closes}).dropna().astype({"close": float})
    table = table[table.date.between(FIRST_DAY, LAST_DAY)]

    if table.empty:
        raise ValueError(f"no closes between {FIRST_DAY} and {LAST_DAY}")

    if not (table.date.is_monotonic_increasing and table.date.is_unique):
        raise ValueError("the dates of the closes are not strictly increasing")

    return table


def parse_yahoo_chart(payload):
    chart = payload["chart"]

    if not chart.get("result"):
        raise ValueError(f"Yahoo returned no chart result, error: {chart.get('error')}")

    result = chart["result"][0]
    timestamps = result.get("timestamp", [])
    closes = result["indicators"]["quote"][0].get("close", [])
    if len(timestamps) != len(closes):
        raise ValueError(f"Yahoo returned {len(timestamps)} timestamps and {len(closes)} closes")

    return closes_table(pd.to_datetime(timestamps, unit="s").normalize(), closes)


def parse_cboe_history(text):
    history = pd.read_csv(StringIO(text))
    return closes_table(pd.to_datetime(history["DATE"], format="%m/%d/%Y"), history["CLOSE"])


def save(table, path):
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False, date_format="%Y-%m-%d")
    temporary.replace(path)


def main():
    start = pd.Timestamp(FIRST_DAY, tz="UTC")
    end = pd.Timestamp(LAST_DAY, tz="UTC") + pd.Timedelta(days=1)
    query = urlencode({"period1": int(start.timestamp()), "period2": int(end.timestamp()), "interval": "1d"})

    sp500 = parse_yahoo_chart(json.loads(fetch(f"{YAHOO_URL}?{query}")))
    vix = parse_cboe_history(fetch(CBOE_URL))

    save(sp500, DATA_FOLDER / SP500_FILE)
    save(vix, DATA_FOLDER / VIX_FILE)


if __name__ == "__main__":
    main()

"""Prepare a 20-day chart window and anonymous technical statistics."""
from datetime import date
from pathlib import Path
from statistics import fmean

from dataflows.price_data import read_window


def get_kline_evidence(price_file: str | Path, prediction_date: str | date) -> tuple[list[dict], dict]:
    """Return local chart rows and model-facing statistics using only prior sessions."""
    history = read_window(price_file, prediction_date, window=200, min_window=20)
    chart_rows = history[-20:]
    latest_close = chart_rows[-1]["close"]
    statistics = {
        "latest_close": latest_close,
        "20_day_high": max(row["high"] for row in chart_rows),
        "20_day_low": min(row["low"] for row in chart_rows),
        "latest_close_distance_from_moving_averages_pct": {},
    }
    for window in (20, 50, 200):
        if len(history) >= window:
            average = fmean(row["close"] for row in history[-window:])
            statistics["latest_close_distance_from_moving_averages_pct"][f"MA{window}"] = round(
                100 * (latest_close / average - 1), 4,
            )

    for name, rows in (
        ("latest_5_trading_days", chart_rows[-5:]),
        ("preceding_5_trading_days", chart_rows[-10:-5]),
    ):
        statistics[name] = {
            "average_intraday_range_pct_of_open": round(
                fmean(100 * (row["high"] - row["low"]) / row["open"] for row in rows), 4,
            ),
            "average_volume": fmean(row["volume"] for row in rows),
        }
    return chart_rows, statistics

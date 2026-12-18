"""Prepare three market series on the same 20-session timeline."""
import csv
from datetime import date
from io import BytesIO
from math import isfinite, nan
from pathlib import Path


def read_window(path, prediction_date, count=20):
    cutoff = date.fromisoformat(prediction_date)
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            session = date.fromisoformat(row["date"])
            if session < cutoff:
                rows.append((
                    session,
                    float(row["sp500_close"]),
                    float(row["vix_close"]) if row["vix_close"] else nan,
                    float(row["dgs10_pct"]) if row["dgs10_pct"] else nan,
                ))
    if count < 1 or len({row[0] for row in rows}) != len(rows):
        raise ValueError("invalid market window")
    if any(not isfinite(close) or close <= 0 for _, close, _, _ in rows):
        raise ValueError("invalid S&P 500 observations")
    if len(rows) < count:
        raise ValueError("insufficient market history")
    return sorted(rows)[-count:]


def draw(rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    if not rows:
        raise ValueError("empty market window")
    _, closes, vix, yields = zip(*rows)
    first_yield = next((value for value in yields if isfinite(value)), nan)
    panels = (
        ("S&P 500", "First session = 100", [100 * close / closes[0] for close in closes], "#315d80"),
        ("VIX", "Index level", vix, "#98602d"),
        ("10-year U.S. Treasury yield", "Change (bp)", [100 * (value - first_yield) for value in yields], "#367360"),
    )
    fig = Figure(figsize=(9, 7.5), dpi=140, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)
    days = range(1, len(rows) + 1)
    for ax, (title, label, values, color) in zip(axes, panels):
        ax.set_title(title, loc="left")
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.plot(days, values, color=color, linewidth=1.8, marker="o", markersize=3)
        missing = sum(not isfinite(value) for value in values)
        if missing:
            ax.text(.99, .93, f"Missing sessions: {missing}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9)
    axes[-1].set_xlabel("Trading session (oldest to newest)")
    axes[-1].set_xticks(sorted({1, len(rows), *range(5, len(rows), 5)}))
    output = BytesIO()
    fig.savefig(output, format="png")
    return output.getvalue()

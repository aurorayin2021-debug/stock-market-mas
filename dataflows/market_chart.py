"""Prepare an anonymous 20-session market index chart."""
import csv
from datetime import date
from io import BytesIO
from pathlib import Path

def read_window(path, prediction_date, count=20):
    cutoff = date.fromisoformat(prediction_date)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = [(date.fromisoformat(row["date"]), float(row["close"])) for row in csv.DictReader(f)]
    if len({d for d, _ in rows}) != len(rows) or any(v <= 0 for _, v in rows):
        raise ValueError("invalid market index observations")
    rows = sorted((d, v) for d, v in rows if d < cutoff)
    if len(rows) < count:
        raise ValueError("insufficient market history")
    return rows[-count:]

def draw(rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    if not rows:
        raise ValueError("empty market window")
    fig = Figure(figsize=(9, 4.5), dpi=120, layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    values = [v / rows[0][1] * 100 for _, v in rows]
    ax.plot(range(1, len(values)+1), values, color="#315d80", linewidth=2)
    ax.set_xlabel("Trading days (oldest to newest)")
    ax.set_ylabel("Market index (first day = 100)")
    ax.set_xticks(sorted({1, (len(values)+1)//2, len(values)}))
    ax.grid(alpha=.2)
    output = BytesIO()
    fig.savefig(output, format="png")
    return output.getvalue()

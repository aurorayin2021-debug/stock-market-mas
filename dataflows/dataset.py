"""Resolve local US experiment inputs and derive direction labels from OHLCV."""
import csv
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from dataflows.news_data import load_exported_news


class USDataset:
    def __init__(self, root):
        self.root = Path(root)
        self.price_root = self.root / "CMIN-Dataset/CMIN-US/price/raw"
        self.news_root = self.root / "US/news"
        self.index_file = self.root / "US/market_index/sp500_2018_2021.csv"
        self.market_context_file = self.index_file.with_name("market_context_2018_2021.csv")
        price_files = sorted(self.price_root.glob("*.csv"))
        self.prices = {p.stem.casefold(): p for p in price_files}
        news_dirs = [p for p in (self.news_root / "masked").iterdir() if p.is_dir()]
        self.news = {p.name.casefold(): p for p in news_dirs}
        if not self.prices or not self.news:
            raise ValueError("缺少 CMIN-US 行情或去敏新闻。")
        if len(self.prices) != len(price_files) or len(self.news) != len(news_dirs):
            raise ValueError("行情或新闻股票代码存在仅大小写不同的重复项。")
        with self.index_file.open(encoding="utf-8-sig", newline="") as stream:
            self.calendar = sorted(date.fromisoformat(r["date"]) for r in csv.DictReader(stream))
        if len(self.calendar) < 2 or len(self.calendar) != len(set(self.calendar)):
            raise ValueError("市场指数日历不足两个交易日或存在重复日期。")
        self.closes = {}
        for key, path in self.prices.items():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                self.closes[key] = {r["Date"]: Decimal(r["Close"]) for r in csv.DictReader(stream)}

    def sessions(self, start, end):
        if start < self.calendar[1] or end > self.calendar[-1] or start > end:
            raise ValueError("起止日期须落在已有日历和可用回看范围内。")
        return [(previous, current) for previous, current in zip(self.calendar, self.calendar[1:])
                if start <= current <= end]

    def headlines(self, stock, previous, current):
        folder = self.news[stock.casefold()].name
        return [
            headline
            for offset in range(1, (current - previous).days + 1)
            for headline in load_exported_news(self.news_root, folder, (previous + timedelta(days=offset)).isoformat())
        ]

    def labels(self, previous, current, stocks=None):
        universe = sorted(self.news.keys() | self.prices.keys())
        if stocks and (missing := set(stocks).difference(universe)):
            raise ValueError(f"股票代码不在数据中：{', '.join(sorted(missing))}")
        rows = []
        for key in universe:
            if stocks and key not in stocks:
                continue
            news = self.news.get(key)
            price = self.prices.get(key)
            if news is not None and price is not None:
                coverage = "matched"
            else:
                coverage = "news_only" if news is not None else "price_only"
            closes = self.closes.get(key, {})
            before = closes.get(previous.isoformat())
            after = closes.get(current.isoformat())
            valid = before is not None and after is not None and before > 0 and after > 0
            change = after / before - 1 if valid else None
            direction = ("UP" if change > 0 else "DOWN" if change < 0 else "FLAT") if valid else ""
            rows.append({
                "stock": news.name if news is not None else price.stem,
                "price_symbol": price.stem if price is not None else "",
                "source_coverage": coverage,
                "previous_date": previous.isoformat(),
                "prediction_date": current.isoformat(),
                "previous_close": before,
                "prediction_close": after,
                "return": change,
                "direction": direction,
                "binary_label": {"UP": 1, "DOWN": 0}.get(direction, ""),
                "status": "ok" if valid else "missing_price",
            })
        return rows

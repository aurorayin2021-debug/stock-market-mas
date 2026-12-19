"""基于本地收盘价准备匿名关联证据；调用者控制目标及预测日期。"""
from __future__ import annotations
import csv
from importlib import import_module
from datetime import date
import math
from pathlib import Path
# The Agent Skills directory name uses a hyphen.
_calculation = import_module("skills.stock-relationship.scripts.transfer_entropy")

# 提供给模型的工具说明；真实股票和日期由程序绑定，不作为工具参数暴露。
TOOL = {"type": "function", "function": {
    "name": "get_relation_evidence",
    "description": "Retrieve anonymized cross-stock relationships, recent returns, and available peer reports.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}}


def _read_prices(path, *, prediction_date):
    prices = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"Date", "Close"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} 缺少 Date 或 Close。")
        for row in reader:
            day = date.fromisoformat(row["Date"])
            if day >= prediction_date:
                continue
            if day in prices:
                raise ValueError(f"{path.name} 有重复日期。")
            value = float(row["Close"])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{path.name} 有无效收盘价。")
            prices[day] = value
    return prices


LOOKBACK_RETURNS = 504
TOP_K = 5


def rolling_returns(prices, sessions):
    """取截至预测日前一交易日的 504 个完整市场日收益率。"""
    window = sessions[-(LOOKBACK_RETURNS + 1):]
    if len(window) != LOOKBACK_RETURNS + 1:
        raise ValueError(f"滚动转移熵估计需要 {LOOKBACK_RETURNS + 1} 个历史交易日的收盘价。")
    returns = {}
    for symbol, closes in prices.items():
        if all(day in closes for day in window):
            values = [float(closes[day]) for day in window]
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"{symbol} 的滚动窗口含无效收盘价。")
            returns[symbol] = [after / before - 1 for before, after in zip(values, values[1:])]
    return returns


def rank_peers(returns, target, *, lag=1, top_k=TOP_K):
    """按同一窗口的转移熵排名，返回匿名证据和仅供本地使用的别名映射。"""
    if lag != 1:
        raise ValueError("当前仅支持一交易日滞后。")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k 必须是正整数。")
    if target not in returns:
        raise ValueError(f"目标股票 {target} 没有完整的 {LOOKBACK_RETURNS} 日收益率窗口。")

    candidates = []
    for symbol, series in returns.items():
        if symbol == target:
            continue
        try:
            score = _calculation.standard_transfer_entropy(series, returns[target], lag=lag)
            corr = _calculation.lagged_correlation(series, returns[target], lag=lag)
        except ValueError:
            continue
        candidates.append((symbol, score, corr))
    if len(candidates) < top_k:
        raise ValueError(f"有效关联候选不足: {len(candidates)}/{top_k}。")

    candidates.sort(key=lambda item: (-item[1], item[0]))
    peers, private_mapping = [], {}
    for rank, (symbol, score, corr) in enumerate(candidates[:top_k], 1):
        alias = f"Stock {rank}"
        private_mapping[alias] = symbol
        peers.append({"stock": alias, "rank": rank, "standard_transfer_entropy": score,
                      "lagged_correlation": corr, "lag_trading_days": lag,
                      "previous_trading_day_return": returns[symbol][-1]})
    evidence = {"target": "Company A", "method": "standard_transfer_entropy",
                "history_return_count": len(returns[target]),
                "note": "Standard transfer entropy measures information in the source past about target current returns beyond target past returns. It does not indicate price direction or establish causality.",
                "related_stocks": peers}
    return evidence, private_mapping


def run(price_dir, target, prediction_date, *, estimator="standard_te", lag=1, top_k=TOP_K):
    """独立按行情目录计算关系证据，真实代码通过私有映射在本地使用。"""
    if estimator != "standard_te":
        raise ValueError("关联指标仅支持标准转移熵 standard_te。")
    paths = sorted(Path(price_dir).glob("*.csv"))
    if target not in {path.stem for path in paths}:
        raise ValueError("目标股票不在本地价格文件的候选池中。")
    prediction = date.fromisoformat(prediction_date)
    prices = {path.stem: _read_prices(path, prediction_date=prediction) for path in paths}
    sessions = sorted(set.union(*(set(closes) for closes in prices.values())))
    return rank_peers(rolling_returns(prices, sessions), target, lag=lag, top_k=top_k)


def get_relation_evidence(price_dir, target, prediction_date, *, estimator="standard_te"):
    """只向 LLM 返回匿名证据；可使用 run 在本地查看私有映射。"""
    evidence, _private_mapping = run(price_dir, target, prediction_date, estimator=estimator)
    return evidence

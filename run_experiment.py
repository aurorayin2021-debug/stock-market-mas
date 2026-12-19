"""Run the US experiment from local inputs in trading-day order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock

from agents import kline_agent, manager_agent, market_agent, news_agent, reflection_agent, relation_agent
from backtest.evaluation import evaluate_predictions
from dataflows import market_chart
from dataflows.dataset import USDataset
from dataflows.kline_chart import draw_candlesticks
from model_client import ModelClient, load_config
from tools import kline_tool, relation_tool

ROOT = Path(__file__).resolve().parent
PLOT_LOCK = Lock()
PREDICTION = re.compile(r"^Prediction:[ \t]*(UP|DOWN|INSUFFICIENT)[ \t]*$", re.I | re.M)
REASON = re.compile(r"^Reason:[ \t]*(.*)", re.I | re.M | re.S)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows):
    stream = StringIO(newline="")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue().encode("utf-8-sig"))


def saved(path, signature, call, *, input_record=None):
    fingerprint = digest(json.dumps(signature, ensure_ascii=False, sort_keys=True, allow_nan=False).encode())
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["signature"] != fingerprint:
            raise ValueError(f"已有缓存与当前输入或模型不一致：{path}。请换一个 --run-id。")
        return record["response"]
    response = call()
    if not response or isinstance(response, str) and not response.strip():
        raise ValueError(f"Agent 返回空结果：{path}")
    record = {"signature": fingerprint, "response": response, **(input_record or {})}
    atomic_write(path, (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    return response


def analyze_individual(dataset, previous, day, symbol, output, client, model, run_key, *, require_news):
    price_file = dataset.prices[symbol]
    news_folder = dataset.news.get(symbol)
    folder = output / (news_folder.name if news_folder is not None else price_file.stem) / day.isoformat()
    headlines = None
    if news_folder is not None:
        try:
            headlines = dataset.headlines(symbol, previous, day)
        except FileNotFoundError:
            if require_news:
                raise
    news = None
    if headlines is not None:
        news = saved(folder / "news/0001.json", [run_key, headlines],
                     lambda: news_agent.analyze(headlines, client=client, model=model),
                     input_record={"headlines": headlines})

    candles, statistics = kline_tool.get_kline_evidence(price_file, day)
    with PLOT_LOCK:
        chart = draw_candlesticks(candles)
    kline = saved(folder / "kline/0001.json", [run_key, digest(chart), statistics],
                  lambda: kline_agent.analyze(kline_agent.build_chart_input(chart, statistics),
                                              client=client, model=model))
    atomic_write(folder / "kline/chart.png", chart)
    return {"news": news, "kline": kline}


def analyze_prediction(reports, evidence, peer_reports, history, folder, client, model, run_key):
    def analyze(role, data, call):
        return saved(folder / role / "0001.json", [run_key, data], call)

    relation = saved(
        folder / "relation/0001.json", [run_key, evidence, peer_reports],
        lambda: relation_agent.analyze_with_tool(client=client, model=model, evidence=evidence,
                                                peer_reports=peer_reports),
        input_record={"peer_reports": peer_reports},
    )
    reports = dict(reports, relation=relation)
    reflection = ""
    if history:
        reflection = analyze("reflection", history,
                             lambda: reflection_agent.analyze(history, client=client, model=model))
    manager_inputs = dict(reports, reflection=reflection) if reflection else reports

    def predict():
        response = manager_agent.analyze(manager_inputs, client=client, model=model)
        if len(PREDICTION.findall(response)) != 1:
            raise ValueError(f"{folder} 的 Manager 没有返回唯一有效的预测。")
        return response

    answer = analyze("manager", manager_inputs, predict)
    return reports, reflection, answer


def run(dataset, sessions, stocks, output, summary, client, model, workers):
    sources = [Path(module.__file__) for module in (
        news_agent, kline_agent, relation_agent, market_agent, reflection_agent, manager_agent,
        kline_tool, relation_tool)]
    sources += [relation_agent.SKILL_PATH, *relation_agent.SKILL_PATH.parent.glob("scripts/*.py"), Path(__file__)]
    run_key = [model, client.base_url, [digest(p.read_bytes()) for p in sorted(sources)],
               [digest(p.read_bytes()) for p in sorted(dataset.prices.values())]]
    history, daily = {}, []
    for i, (previous, day) in enumerate(sessions):
        date_text = day.isoformat()
        window = [d for _, d in sessions[max(0, i - 5):i]]
        rows = dataset.labels(previous, day, stocks)
        label_file = dataset.root / "US/labels_clean" / f"{day}.csv"
        market_image = market_chart.draw(market_chart.read_window(dataset.market_context_file, date_text))
        market_folder = output / "_market" / date_text
        market = saved(market_folder / "0001.json", [run_key, digest(market_image)],
                       lambda: market_agent.analyze(market_image, client=client, model=model))
        atomic_write(market_folder / "chart.png", market_image)

        targets = {row["stock"]: row["price_symbol"].casefold()
                   for row in rows if row["source_coverage"] == "matched"}
        relationships = {}
        if targets:
            end = dataset.calendar.index(day)
            start = max(0, end - relation_tool.LOOKBACK_RETURNS - 1)
            sessions_before = [d.isoformat() for d in dataset.calendar[start:end]]
            returns = relation_tool.rolling_returns(dataset.closes, sessions_before)
            relationships = {stock: relation_tool.rank_peers(returns, symbol)
                             for stock, symbol in targets.items()}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            target_symbols = set(targets.values())
            peer_symbols = {symbol for _, mapping in relationships.values() for symbol in mapping.values()}
            analysis_jobs = {
                symbol: pool.submit(analyze_individual, dataset, previous, day, symbol, output,
                                    client, model, run_key, require_news=symbol in target_symbols)
                for symbol in sorted(target_symbols | peer_symbols)
            }
            individual = {symbol: job.result() for symbol, job in analysis_jobs.items()}

            jobs = {}
            for stock, symbol in targets.items():
                evidence, mapping = relationships[stock]
                peer_reports = {alias: individual[peer] for alias, peer in mapping.items()}
                reports = dict(individual[symbol], market=market)
                prior = [history[(stock, d)] for d in window if (stock, d) in history]
                jobs[stock] = pool.submit(analyze_prediction, reports, evidence, peer_reports, prior,
                                          output / stock / date_text, client, model, run_key)
            answers = {}
            for row in rows:
                stock, actual = row["stock"], row["direction"]
                if stock not in jobs:
                    row["prediction_status"] = "not_run"
                    continue
                reports, reflection, answer = jobs[stock].result()
                answers[stock] = answer
                prediction = PREDICTION.findall(answer)[0].upper()
                status = "abstained" if prediction == "INSUFFICIENT" else (
                    "evaluated" if actual in ("UP", "DOWN") else "flat_or_missing_label")
                reason = REASON.search(answer)
                row.update(prediction=prediction, prediction_reason=reason.group(1).strip() if reason else "",
                           prediction_status=status, comparison=(
                               ("correct" if prediction == actual else "incorrect") if status == "evaluated" else ""),
                           news_agent_output=reports["news"],
                           kline_agent_output=reports["kline"],
                           relation_agent_output=json.dumps(reports["relation"], ensure_ascii=False),
                           market_agent_output=market, reflection_agent_output=reflection, manager_agent_output=answer)
                if prediction in ("UP", "DOWN") and actual:
                    history[(stock, day)] = {"analyst_reports": reports, "manager_response": answer,
                                             "prediction": prediction, "actual_direction": actual}
        scores = evaluate_predictions(answers, label_file)
        write_csv(summary / f"{day}.csv", rows)
        daily.append({"prediction_date": day, **scores})
        totals = {key: sum(row[key] for row in daily) for key in scores if key != "accuracy"}
        totals["accuracy"] = totals["correct"] / totals["evaluated"] if totals["evaluated"] else None
        write_csv(summary / "accuracy.csv", [*daily, {"prediction_date": "TOTAL", **totals}])
        print(day, f'{scores["correct"]}/{scores["evaluated"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2021, 2, 1), help="首个预测日，默认 2021-02-01")
    parser.add_argument("--end", type=date.fromisoformat, default=date(2021, 2, 28), help="预测区间结束日（含），默认 2021-02-28")
    parser.add_argument("--stocks", nargs="+", help="只运行指定股票，默认使用全部股票")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", help="模型名，优先于 MODEL_NAME，未设置时使用 deepseek-flash")
    parser.add_argument("--run-id", default="us_2021_02_deepseek_flash_top5", help="结果子目录名，续跑用相同名称")
    parser.add_argument("--prepare-only", action="store_true", help="只生成干净参考答案，不调用模型")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("workers 应为 1–32，run-id 仅支持字母、数字、下划线和连字符。")
    dataset = USDataset(args.data_root)
    sessions = dataset.sessions(args.start, args.end)
    if not sessions:
        parser.error("起止日期范围内没有交易日。")
    stocks = {stock.casefold() for stock in args.stocks} if args.stocks else None
    for previous, day in sessions:
        write_csv(dataset.root / "US/labels_clean" / f"{day}.csv", dataset.labels(previous, day))
    if args.prepare_only:
        print(f"已生成 {len(sessions)} 个交易日的参考答案。")
        return
    load_config(ROOT / ".env")
    model = args.model or os.getenv("MODEL_NAME") or "deepseek-flash"
    client = ModelClient.from_environment()
    run(dataset, sessions, stocks, ROOT / "outputs/analysts_with_reasons" / args.run_id,
        ROOT / "output_summary" / args.run_id, client, model, args.workers)


if __name__ == "__main__":
    main()

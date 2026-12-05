"""February experiment: updated news, standard TE, market and rolling reflection."""
import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agents import news_agent, manager_agent_v2 as manager_agent, standard_relation_agent, market_agent, reflection_agent
from dataflows import market_chart
from dataflows.analyst_cache import load_analyst_cache
from model_client import ModelClient, text_content
from run_analysts import _load_config, _write_new, _write_bytes
from run_reflection import baseline_file, read_csv, checked_call
from run_relation_manager_batch import _parse, price_digest
import run_feb2021_v1 as old

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/analysts_with_reasons/feb2021_updated'
SUM = ROOT / 'output_summary/feb2021_updated'
INDEX = ROOT / 'data/US/market_index/sp500_2018_2021.csv'
MODEL = 'deepseek-flash'
RUN_FINGERPRINT = ''

def hash_of(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()

def saved(path, signature_input, func, metadata=None):
    signature = hash_of({'run': RUN_FINGERPRINT, 'input': signature_input})
    if path.exists():
        item = json.loads(path.read_text(encoding='utf-8'))
        if item.get('signature') != signature:
            raise ValueError(f'cache input mismatch: {path}')
        return item['response']
    for attempt in range(3):
        try:
            value = checked_call(func)
            if value is None or value == '' or value == {} or (isinstance(value, str) and not value.strip()):
                if attempt == 2:
                    raise ValueError(f'empty model output: {path}')
                time.sleep(2 ** attempt)
                continue
            break
        except (TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    _write_new(path, {'signature': signature, 'response': value, **(metadata or {})})
    return value

def market(day, client, model):
    rows = market_chart.read_window(INDEX, day)
    chart = market_chart.draw(rows)
    folder = OUT / '_market' / day
    image = folder / 'chart.png'
    if image.exists():
        if image.read_bytes() != chart: raise ValueError('market chart cache mismatch')
    else: _write_bytes(image, chart)
    signature = {'image': hashlib.sha256(chart).hexdigest(), 'model': model,
                 'prompt': market_agent.PROMPT, 'instruction': market_agent.INSTRUCTION}
    return saved(folder / '0001.json', signature, lambda: market_agent.analyze(chart, client=client, model=model))

def analyze_stock(row, day, history, market_report, client, model):
    stock = row['stock']
    folder = OUT / stock / day
    headlines = old.load_window(old.NEWS, stock, day)
    news = []
    for i, headline in enumerate(headlines, 1):
        signature = {'input': headline, 'model': model, 'prompt': news_agent.PROMPT, 'instruction': news_agent.INSTRUCTION}
        news.append(saved(folder / 'news' / f'{i:04d}.json', signature,
                          lambda h=headline: news_agent.analyze(h, client=client, model=model),
                          {'index': i, 'text': headline}))
    original_root = old.MON if len(old.news_days(day)) > 1 else old.OUT
    original, provenance = load_analyst_cache(original_root, stock, day)
    kline = original['kline']
    price_matches = [p for p in old.PRICE.glob('*.csv') if p.stem.casefold() == stock.casefold()]
    if len(price_matches) != 1:
        raise ValueError('no unique matching price file')
    task = {'stock': price_matches[0].stem, 'price_root': str(old.PRICE), 'prediction_date': day, 'estimator': 'standard_te'}
    signature = {'stock': stock, 'day': day, 'model': model, 'prompt': standard_relation_agent.PROMPT,
                 'instruction': standard_relation_agent.INSTRUCTION,
                 'skill': standard_relation_agent.SKILL_PATH.read_text(encoding='utf-8'), 'estimator': 'standard_te'}
    relation = saved(folder / 'relation/0001.json', signature,
                     lambda: standard_relation_agent.analyze_with_tool(task, client=client, model=model))
    reports = {'news': news, 'kline': kline, 'relation': relation, 'market': market_report}
    reflection = ''
    if history:
        prompt = 'Review these completed previous predictions for the same stock, from oldest to newest. Summarize cautious observations across the available cases; do not make a new prediction or infer causes from outcomes.'
        content = prompt + '\n\n[Completed previous predictions]: ' + text_content(history)
        system = 'You are a stock prediction reflection analyst. Review completed historical predictions and their outcomes. Describe cautious observations, not new forecasts.'
        sig = {'input': history, 'model': model, 'system': system, 'instruction': prompt}
        reflection = saved(folder / 'reflection/0001.json', sig,
                           lambda: client.complete(model=model, prompt=system, content=content))
        reports['reflection'] = reflection
    sig = {'reports': reports, 'model': model, 'prompt': manager_agent.PROMPT, 'instruction': manager_agent.INSTRUCTION}
    def predict():
        answer = manager_agent.analyze(reports, client=client, model=model)
        if _parse(answer)[0] not in ('UP', 'DOWN', 'INSUFFICIENT'):
            raise ValueError('invalid manager prediction')
        return answer
    answer = saved(folder / 'manager/0001.json', sig, predict)
    prediction, reason = _parse(answer)
    result = dict(row)
    result.update(prediction=prediction, prediction_reason=reason, manager_agent_output=answer,
                  news_agent_output=json.dumps(news, ensure_ascii=False), kline_agent_output=kline,
                  relation_agent_output=json.dumps(relation, ensure_ascii=False), market_agent_output=market_report,
                  reflection_agent_output=reflection, reflection_count=str(len(history)), comparison='')
    actual = row.get('direction', '').upper()
    if prediction in ('UP', 'DOWN') and actual in ('UP', 'DOWN'):
        result.update(prediction_status='evaluated', comparison='correct' if prediction == actual else 'incorrect')
    else:
        result['prediction_status'] = 'abstained' if prediction == 'INSUFFICIENT' else 'flat_or_missing_label'
    return result, {'analyst_reports': {k: v for k, v in reports.items() if k != 'reflection'},
                    'manager_response': answer, 'prediction': prediction, 'actual_direction': actual}

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def main():
    global RUN_FINGERPRINT
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--through', default='2021-02-26')
    p.add_argument('--stocks', nargs='*')
    args = p.parse_args()
    if not 1 <= args.workers <= 32: p.error('workers must be 1 to 32')
    _load_config(); client = ModelClient.from_environment()
    files = [ROOT / 'tools/standard_relation_tool.py', ROOT / 'skills/transfer_entropy/scripts/standard_transfer_entropy.py']
    # Preserve the fingerprint of the initial runner: this revision only resolves case-insensitive
    # file names for stocks that failed before producing any relation result.
    runner_hash = 'e236ec51c448e90726c01823d1fcb4084609eb0619145edf4373090d9c39adff'
    RUN_FINGERPRINT = hash_of({'prices': price_digest(old.PRICE), 'provider': client.base_url,
                               'code': [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] + [runner_hash]})
    days = [d for d in old.calendar() if '2021-02-02' <= d <= min(args.through, '2021-02-26')]
    history = {}
    for i, day in enumerate(days):
        source = read_csv(baseline_file(day))
        if args.stocks:
            selected = {s.upper() for s in args.stocks}
            source = [r for r in source if r['stock'].upper() in selected]
        market_report = market(day, client, MODEL)
        results, errors = {}, []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for row in source:
                if row.get('source_coverage') != 'matched':
                    row.update(prediction='', prediction_status='not_run', comparison=''); results[row['stock']] = row
                    continue
                # Only the preceding five trading dates are eligible, no substitution for missing records.
                recent = [history.get((row['stock'], d)) for d in days[max(0, i-5):i]]
                recent = [x for x in recent if x is not None]
                futures[pool.submit(analyze_stock, row, day, recent, market_report, client, MODEL)] = row
            for future in as_completed(futures):
                row = futures[future]
                try:
                    result, record = future.result(); results[row['stock']] = result
                    if record['prediction'] in ('UP', 'DOWN') and record['actual_direction'] in ('UP', 'DOWN', 'FLAT'):
                        history[(row['stock'], day)] = record
                    print(day, row['stock'], result['prediction_status'], flush=True)
                except Exception as e:
                    failed = dict(row); failed.update(prediction='', prediction_status='failed', comparison='', error=f'{type(e).__name__}: {e}')
                    results[row['stock']] = failed; errors.append(row['stock'])
                write_csv(SUM / (day + '.csv'), [results[r['stock']] for r in source if r['stock'] in results])
        ordered = [results[r['stock']] for r in source]
        write_csv(SUM / (day + '.csv'), ordered)
        evaluated = [r for r in ordered if r.get('prediction_status') == 'evaluated']
        print('DAY', day, sum(r.get('comparison') == 'correct' for r in evaluated), len(evaluated), 'failed', len(errors), flush=True)
        if errors: raise RuntimeError(f'{day}: failed stocks {errors}; restart to resume')

if __name__ == '__main__': main()

"""March continuation of the updated February experiment, with rolling reflections."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import threading
import time

import run_feb2021_updated as engine
import run_feb2021_v1 as old
from agents import kline_agent
from dataflows.kline_chart import draw_candlesticks
from dataflows.price_data import read_window
from model_client import ModelClient
from run_analysts import _load_config, _write_bytes
from run_relation_manager_batch import price_digest

ROOT = Path(__file__).resolve().parent
engine.OUT = ROOT / 'outputs/analysts_with_reasons/march2021_updated'
engine.SUM = ROOT / 'output_summary/march2021_updated'
FEB = ROOT / 'output_summary/feb2021_updated'
LABELS = ROOT / 'data/US/labels'
MODEL = 'deepseek-flash'
PLOT_LOCK = threading.Lock()

def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def calendar():
    return [r['date'] for r in read_rows(engine.INDEX) if '2021-02-01' <= r['date'] <= '2021-03-31']

old.calendar = calendar

def make_kline_cache(client):
    """Use only prices before prediction day, saving the anonymous chart and response."""
    def load(_cache_root, stock, day):
        files = [p for p in old.PRICE.glob('*.csv') if p.stem.casefold() == stock.casefold()]
        if len(files) != 1: raise ValueError('no unique price file')
        data = read_window(files[0], day, window=20)
        with PLOT_LOCK:
            chart = draw_candlesticks(data)
        folder = engine.OUT / stock / day / 'kline'
        image = folder / 'chart.png'
        if image.exists():
            if image.read_bytes() != chart: raise ValueError('kline chart cache mismatch')
        else: _write_bytes(image, chart)
        sig = {'image':hashlib.sha256(chart).hexdigest(), 'model':MODEL,
               'prompt':kline_agent.PROMPT, 'instruction':kline_agent.INSTRUCTION}
        result = engine.saved(folder/'0001.json', sig,
            lambda: kline_agent.analyze(chart, client=client, model=MODEL), {'index':1})
        return {'kline':result}, {'chart_hash':sig['image']}
    return load

def previous_record(row):
    """Reconstruct exactly what February reflection used, without prior reflections."""
    reports = {'news':json.loads(row['news_agent_output']), 'kline':row['kline_agent_output'],
               'relation':json.loads(row['relation_agent_output']), 'market':row['market_agent_output']}
    return {'analyst_reports':reports, 'manager_response':row['manager_agent_output'],
            'prediction':row['prediction'].upper(), 'actual_direction':row['direction'].upper()}

def update_summary():
    daily=[]
    for path in sorted(engine.SUM.glob('2021-03-*.csv')):
        data=read_rows(path)
        if len(data) != 114 or any(r.get('prediction_status') == 'failed' for r in data):
            continue
        evaluated=[r for r in data if r.get('prediction_status')=='evaluated']
        correct=sum(r.get('comparison')=='correct' for r in evaluated)
        daily.append({'prediction_date':path.stem, 'correct':correct, 'evaluable':len(evaluated),
                      'accuracy':f'{correct/len(evaluated):.6f}' if evaluated else '',
                      'abstained':sum(r.get('prediction_status')=='abstained' for r in data),
                      'flat_or_missing':sum(r.get('prediction_status')=='flat_or_missing_label' for r in data),
                      'failed':sum(r.get('prediction_status')=='failed' for r in data),
                      'unmatched':sum(r.get('prediction_status')=='not_run' for r in data),
                      'source_no_records':sum(bool(r.get('news_source_no_records_dates')) for r in data)})
    if daily:
        total=sum(x['evaluable'] for x in daily); correct=sum(x['correct'] for x in daily)
        aggregate={'prediction_date':'TOTAL','correct':correct,'evaluable':total,
                   'accuracy':f'{correct/total:.6f}' if total else ''}
        for key in ('abstained','flat_or_missing','failed','unmatched','source_no_records'):
            aggregate[key]=sum(x[key] for x in daily)
        engine.write_csv(engine.SUM/'monthly_accuracy.csv',daily+[aggregate])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--through', default='2021-03-31')
    parser.add_argument('--stocks', nargs='*')
    args = parser.parse_args()
    if not 1 <= args.workers <= 32: parser.error('workers must be between 1 and 32')
    date.fromisoformat(args.through)
    _load_config(); client = ModelClient.from_environment()
    original_write = engine.write_csv
    def retry_write(path, rows):
        for attempt in range(12):
            try:
                return original_write(path, rows)
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(1)
    engine.write_csv = retry_write
    original_manager = engine.manager_agent.analyze
    def retry_manager(*args, **kwargs):
        for _ in range(3):
            response = original_manager(*args, **kwargs)
            if engine._parse(response)[0] in ('UP','DOWN','INSUFFICIENT'):
                return response
        raise ValueError('manager returned invalid format after three attempts')
    engine.manager_agent.analyze = retry_manager
    code = [Path(engine.__file__), ROOT/'agents/news_agent.py',
            ROOT/'agents/kline_agent.py', ROOT/'agents/manager_agent_v2.py',
            ROOT/'agents/market_agent.py', ROOT/'tools/standard_relation_tool.py',
            ROOT/'skills/transfer_entropy/scripts/standard_transfer_entropy.py']
    # Scheduling changes do not alter the model inputs or outputs already cached.
    initial_runner_hash = '056efedbe17a3e6c9ef57ee3f81d97785d58c888fa55586a5131187ac438240d'
    engine.RUN_FINGERPRINT = engine.hash_of({'prices':price_digest(old.PRICE), 'provider':client.base_url,
         'code':[initial_runner_hash]+[hashlib.sha256(p.read_bytes()).hexdigest() for p in code]})
    engine.load_analyst_cache = make_kline_cache(client)
    trading_days = calendar()
    march = [d for d in trading_days if '2021-03-01' <= d <= min(args.through,'2021-03-31')]
    history = {}
    for day in [d for d in trading_days if '2021-02-22' <= d <= '2021-02-26']:
        for row in read_rows(FEB / (day+'.csv')):
            if row.get('prediction','').upper() in ('UP','DOWN') and row.get('direction','').upper() in ('UP','DOWN','FLAT'):
                history[(row['stock'],day)] = previous_record(row)
    for day in march:
        source = read_rows(LABELS / (day+'.csv'))
        if args.stocks:
            wanted={s.upper() for s in args.stocks}; source=[r for r in source if r['stock'].upper() in wanted]
        market_report = engine.market(day,client,MODEL)
        position=trading_days.index(day)
        prior=trading_days[max(0,position-5):position]
        results={};errors=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={}
            news_days = old.news_days(day)
            def priority(row):
                if row.get('source_coverage') != 'matched': return -1
                return len(old.load_window(old.NEWS, row['stock'], day))
            for row in sorted(source, key=priority, reverse=True):
                if row.get('source_coverage') != 'matched':
                    row.update(prediction='',prediction_status='not_run',comparison='');results[row['stock']]=row
                    continue
                row['news_source_no_records_dates']=','.join(d for d in news_days if (old.NEWS/'masked'/row['stock']/d).stat().st_size == 0)
                recent=[history[(row['stock'],d)] for d in prior if (row['stock'],d) in history]
                futures[pool.submit(engine.analyze_stock,row,day,recent,market_report,client,MODEL)]=row
            for future in as_completed(futures):
                row=futures[future]
                try:
                    result,record=future.result();results[row['stock']]=result
                    if record['prediction'] in ('UP','DOWN') and record['actual_direction'] in ('UP','DOWN','FLAT'):
                        history[(row['stock'],day)]=record
                    print(day,row['stock'],result['prediction_status'],flush=True)
                except Exception as exc:
                    failed=dict(row);failed.update(prediction='',prediction_status='failed',comparison='',error=f'{type(exc).__name__}: {exc}')
                    results[row['stock']]=failed;errors.append(row['stock'])
        ordered=[results[r['stock']] for r in source]
        engine.write_csv(engine.SUM/(day+'.csv'),ordered)
        valid=[r for r in ordered if r.get('prediction_status')=='evaluated']
        print('DAY',day,sum(r.get('comparison')=='correct' for r in valid),len(valid),'failed',len(errors),flush=True)
        if errors: raise RuntimeError(f'{day}: failed stocks {errors}; restart to resume')
        update_summary()

if __name__ == '__main__': main()

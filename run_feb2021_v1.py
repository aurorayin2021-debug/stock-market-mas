"""Independent February experiment runner. Run from the project root.

Ordinary runs use the original outputs directory. Runs following multiple
nontrading days use a separate subdirectory for the expanded news window.
This runner preserves source files and reference labels. Analyst and manager
caches are checked against stored signatures. The optional --reuse-prior-summaries
switch reuses February 2–5 CSV summaries without validating their provenance.
"""
import argparse
import csv
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
from run_analysts import _load_config
from model_client import ModelClient
import run_analysts_batch as batch
from agents import news_agent
from dataflows.news_data import load_exported_news
from dataflows.analyst_cache import load_analyst_cache
from run_relation_manager_batch import price_digest, process, _parse

DATA = PROJECT / 'data'
PRICE = DATA / 'CMIN-Dataset/CMIN-US/price/raw'
NEWS = DATA / 'US/news'
OUT = PROJECT / 'outputs/analysts_with_reasons'
SUMMARY = PROJECT / 'output_summary'
MON = OUT / 'feb2021_monday'
FIELDS = ['stock','price_symbol','source_coverage','previous_date','prediction_date','previous_close','prediction_close','return','direction','binary_label','status','prediction','prediction_reason','prediction_status','comparison','news_agent_output','kline_agent_output','relation_agent_output','manager_agent_output']

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

@lru_cache(maxsize=1)
def calendar():
    # The market's observed dates are inferred from the union of downloaded prices.
    dates = set()
    for path in PRICE.glob('*.csv'):
        for row in rows(path):
            if '2021-01-01' <= row['Date'] <= '2021-02-28':
                dates.add(row['Date'])
    return sorted(dates)

def news_days(day):
    d = date.fromisoformat(day)
    trading_days = calendar()
    try:
        index = trading_days.index(day)
    except ValueError as exc:
        raise ValueError(f'Not a trading day in the price data: {day}') from exc
    if index == 0:
        raise ValueError(f'No previous trading day in the price data: {day}')
    previous = date.fromisoformat(trading_days[index - 1])
    return [(previous + timedelta(days=n)).isoformat()
            for n in range((d - previous).days)]

def load_window(root, stock, prediction_date):
    result = []
    for day in news_days(prediction_date):
        # Reuse the original validator by asking for the day following each date.
        nxt = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        result.extend(load_exported_news(root, stock, nxt))
    return result

ORIGINAL_INSTRUCTION = news_agent.INSTRUCTION
ORIGINAL_ANALYZE = news_agent.analyze
def monday_analyze(news, *, client, model):
    content = f'{news_agent.INSTRUCTION}\n\n[Stock]: Company A\n[News]: {news}\n[Publication time]: Before the prediction day'
    return client.complete(model=model, prompt=news_agent.PROMPT, content=content)

def base_row(stock, day, prev, prices):
    row = dict.fromkeys(FIELDS, '')
    row.update(stock=stock, price_symbol=stock, prediction_date=day, previous_date=prev)
    if prev not in prices or day not in prices:
        row.update(source_coverage='unmatched',status='missing_price',prediction_status='not_run')
        return row
    a,b = Decimal(prices[prev]),Decimal(prices[day])
    r=(b/a)-1
    row.update(source_coverage='matched',previous_close=str(a),prediction_close=str(b),return_=str(r),
               direction='up' if r>0 else 'down' if r<0 else 'flat',
               binary_label='1' if r>0 else '0' if r<0 else '',status='ok' if r else 'flat')
    row['return']=row.pop('return_')
    return row

def write_summary(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(result)
    temp.replace(path)

def run_day(day, prev, client, workers, model, fingerprint, reference):
    multi_day = len(news_days(day)) > 1
    root = MON if multi_day else OUT
    prices = {p.stem.upper():p for p in PRICE.glob('*.csv')}
    original=rows(reference)
    stocks = [r['stock'] for r in original]
    coverage = {r['stock']:r['source_coverage'] for r in original}
    result=[]; ready=[]
    for stock in stocks:
        by_date={r['Date']:r['Close'] for r in rows(prices[stock.upper()])} if stock.upper() in prices else {}
        row=base_row(stock,day,prev,by_date); result.append(row)
        row['source_coverage']=coverage[stock]
        if coverage[stock] != 'matched':
            row['prediction_status']='not_run'
            continue
        missing=[d for d in news_days(day) if not (NEWS/'masked'/stock/d).is_file()]
        if missing:
            row.update(prediction_status='missing_news',prediction_reason='Missing masked news files: '+', '.join(missing))
        elif row['status']=='ok' or row['status']=='flat':
            ready.append(stock)
    if multi_day:
        # Reuse charts/outputs from the exact same price date only; input hashes are
        # still revalidated by the existing batch runner.
        for stock in ready:
            src=OUT/stock/day/'kline'; dst=root/stock/day/'kline'
            if src.is_dir() and not dst.exists():
                dst.parent.mkdir(parents=True,exist_ok=True); shutil.copytree(src,dst)
        batch.load_exported_news=load_window
        news_agent.INSTRUCTION=ORIGINAL_INSTRUCTION+'\nThe news was published before the prediction day.'
        news_agent.analyze=monday_analyze
    else:
        batch.load_exported_news=load_exported_news
        news_agent.INSTRUCTION=ORIGINAL_INSTRUCTION
        news_agent.analyze=ORIGINAL_ANALYZE
    if ready:
        stats=batch.run_batch(ready,day,client=client,model=model,concurrency=workers,data_root=str(DATA),output_root=str(root))
        print('ANALYST',day,json.dumps(stats,ensure_ascii=False),flush=True)
        if stats.get('stop_reason'):
            raise RuntimeError('Stopped: '+str(stats['stop_reason']))
    valid=[]
    for stock in ready:
        try:
            load_analyst_cache(root,stock,day); valid.append(stock)
        except Exception as e:
            row=next(x for x in result if x['stock']==stock)
            row.update(prediction_status='analyst_incomplete',prediction_reason=str(e))
    suffix = ('_three_day.csv' if date.fromisoformat(day).weekday() == 0
              else '_holiday_window.csv') if multi_day else '_feb2021.csv'
    path=SUMMARY / (day+suffix)
    write_summary(path,result)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending=iter(valid); fs={}; stopped=False
        def submit():
            s=next(pending,None)
            if s is not None:
                fs[pool.submit(process,s,day,data_root=str(DATA),cache_root=str(root),output_root=str(root),model=model,price_fingerprint=fingerprint,client=client)]=s
        for _ in range(workers): submit()
        while fs:
          done,_=wait(fs,return_when=FIRST_COMPLETED)
          for f in done:
            s=fs.pop(f); row=next(x for x in result if x['stock']==s)
            try:
                val=f.result(); pred, reason=_parse(val['response'])
                cached,_=load_analyst_cache(root,s,day)
                rel=json.loads((root/s/day/'relation/0001.json').read_text(encoding='utf-8'))['result']
                row.update(prediction=pred,prediction_reason=reason,
                           news_agent_output=json.dumps(cached['news'],ensure_ascii=False),
                           kline_agent_output=cached['kline'],relation_agent_output=json.dumps(rel,ensure_ascii=False),
                           manager_agent_output=val['response'])
                if pred in ('UP','DOWN') and row['direction'] in ('up','down'):
                    row['prediction_status']='evaluated'; row['comparison']='correct' if pred.lower()==row['direction'] else 'incorrect'
                elif pred=='INSUFFICIENT': row['prediction_status']='abstained'
                else: row['prediction_status']='invalid_or_flat'
            except Exception as e:
                row.update(prediction_status='failed',prediction_reason=f'{type(e).__name__}: {e}')
                if 'HTTP 401' in str(e) or 'HTTP 402' in str(e): stopped=True
            print(day,s,row['prediction_status'],flush=True)
            write_summary(path,result)
            if not stopped: submit()
        if stopped:
            raise RuntimeError('Stopped due to authentication or balance error; saved completed results.')
    write_summary(path,result)
    evaluated=sum(r['prediction_status']=='evaluated' for r in result)
    correct=sum(r['comparison']=='correct' for r in result)
    print('DAY',day,correct,evaluated,(correct/evaluated if evaluated else None),str(path),flush=True)

def main():
    p=argparse.ArgumentParser(description='Run the first-version February 2021 experiment.')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--date', help='Run one prediction date (YYYY-MM-DD).')
    p.add_argument('--model', default='deepseek-flash')
    p.add_argument('--reference', type=Path, default=DATA/'US/labels/2021-02-02.pre_predictions.bak.csv', help='Reference CSV defining the stock sample and source_coverage.')
    p.add_argument('--reuse-prior-summaries', action='store_true', help='Reuse existing Feb 2–5 summaries, as in the recorded experiment.')
    args=p.parse_args()
    if not 1 <= args.workers <= 32:
        p.error('workers must be between 1 and 32')
    if not args.reference.is_file():
        p.error(f'reference CSV not found: {args.reference}')
    if args.date:
        date.fromisoformat(args.date)
        if args.date not in calendar() or not args.date.startswith('2021-02-'):
            p.error('date must be an observed trading day in February 2021')
    _load_config(); client=ModelClient.from_environment(); fp=price_digest(PRICE)
    days=calendar()
    for i,day in enumerate(days):
        if day.startswith('2021-02-') and i and (not args.date or args.date==day):
            if args.reuse_prior_summaries and day in ('2021-02-02','2021-02-03','2021-02-04','2021-02-05') and (SUMMARY/(day+'.csv')).is_file():
                print('REUSE',day,str(SUMMARY/(day+'.csv')),flush=True)
                continue
            run_day(day,days[i-1],client,args.workers,args.model,fp,args.reference)

if __name__=='__main__': main()

"""GPT-6 Luna comparison: cold-start February warm-up and March evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from pathlib import Path
import threading
import time

import run_feb2021_updated as engine
import run_feb2021_v1 as old
from agents import kline_agent
from dataflows.kline_chart import draw_candlesticks
from dataflows.price_data import read_window
from openai_luna_client import OpenAILunaClient
from run_analysts import _write_bytes
from run_reflection import baseline_file, read_csv
from run_relation_manager_batch import price_digest

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/analysts_with_reasons/openai_luna_v1'
SUM=ROOT/'output_summary/openai_luna_v1'
MODEL='gpt-6-luna'
LOCK=threading.Lock()

def key_from_env():
    found=[]
    for line in (ROOT/'.env').read_text(encoding='utf-8-sig').splitlines():
        key,sep,value=line.partition('=')
        if sep and key.strip()=='OPENAI_API_KEY': found.append(value.strip().strip('"').strip("'"))
    if len(found)!=1 or not found[0] or not found[0].isascii():
        raise ValueError('OPENAI_API_KEY is missing, duplicated or invalid')
    return found[0]

def calendar():
    with engine.INDEX.open(encoding='utf-8-sig',newline='') as f:
        return [r['date'] for r in csv.DictReader(f) if '2021-02-01' <= r['date'] <= '2021-03-05']

def make_kline_cache(client):
    def load(_root,stock,day):
        files=[p for p in old.PRICE.glob('*.csv') if p.stem.casefold()==stock.casefold()]
        if len(files)!=1: raise ValueError('no unique price file')
        data=read_window(files[0],day,window=20)
        with LOCK: chart=draw_candlesticks(data)
        folder=OUT/stock/day/'kline'; image=folder/'chart.png'
        if image.exists():
            if image.read_bytes()!=chart: raise ValueError('kline chart cache mismatch')
        else: _write_bytes(image,chart)
        sig={'image':hashlib.sha256(chart).hexdigest(),'model':MODEL,'prompt':kline_agent.PROMPT,'instruction':kline_agent.INSTRUCTION}
        answer=engine.saved(folder/'0001.json',sig,lambda:kline_agent.analyze(chart,client=client,model=MODEL),{'index':1})
        return {'kline':answer}, {'chart_hash':sig['image']}
    return load

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--through',default='2021-02-23')
    p.add_argument('--stocks',nargs='*',default=['BAC'])
    p.add_argument('--all',action='store_true')
    args=p.parse_args()
    if not 1<=args.workers<=24: p.error('workers must be 1 to 24')
    old.calendar=calendar
    engine.OUT=OUT; engine.SUM=SUM
    client=OpenAILunaClient(api_key=key_from_env(),usage_path=OUT/'usage.jsonl')
    files=[Path(engine.__file__),ROOT/'agents/news_agent.py',
           ROOT/'agents/kline_agent.py',ROOT/'agents/manager_agent_v2.py',ROOT/'agents/market_agent.py',
           ROOT/'tools/standard_relation_tool.py',ROOT/'skills/transfer_entropy/scripts/standard_transfer_entropy.py']
    # Network error handling changed; previously saved model inputs remain identical.
    original_hashes=['997d741c5e72ee6a4a31a5d4f363ff0b01a1874eae13032d2294bedc7e131e76',
                     'd3faf491810b1b4a58a7379597ab60f070908510983355c565af9eeb9e819ebc']
    engine.RUN_FINGERPRINT=engine.hash_of({'prices':price_digest(old.PRICE),'provider':client.base_url,
        'code':original_hashes+[hashlib.sha256(f.read_bytes()).hexdigest() for f in files]})
    engine.load_analyst_cache=make_kline_cache(client)
    original=engine.manager_agent.analyze
    def retry_manager(*a,**k):
        for _ in range(3):
            response=original(*a,**k)
            if engine._parse(response)[0] in ('UP','DOWN','INSUFFICIENT'): return response
        raise ValueError('manager output format invalid after three attempts')
    engine.manager_agent.analyze=retry_manager
    days=[d for d in calendar() if '2021-02-22'<=d<=min(args.through,'2021-03-05')]
    history={}
    for i,day in enumerate(days):
        source=read_csv(baseline_file(day)) if day.startswith('2021-02') else read_csv(ROOT/'data/US/labels'/(day+'.csv'))
        if not args.all:
            selected={s.upper() for s in args.stocks};source=[r for r in source if r['stock'].upper() in selected]
        market=engine.market(day,client,MODEL)
        results={}; errors=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs={}
            for row in source:
                if row.get('source_coverage')!='matched':
                    row.update(prediction='',prediction_status='not_run',comparison='');results[row['stock']]=row;continue
                recent=[history[(row['stock'],d)] for d in days[max(0,i-5):i] if (row['stock'],d) in history]
                jobs[pool.submit(engine.analyze_stock,row,day,recent,market,client,MODEL)]=row
            for future in as_completed(jobs):
                row=jobs[future]
                try:
                    item,record=future.result();results[row['stock']]=item
                    if record['prediction'] in ('UP','DOWN') and record['actual_direction'] in ('UP','DOWN','FLAT'):
                        history[(row['stock'],day)]=record
                    print(day,row['stock'],item['prediction_status'],flush=True)
                except Exception as e:
                    item=dict(row);item.update(prediction='',prediction_status='failed',comparison='',error=f'{type(e).__name__}: {e}')
                    results[row['stock']]=item;errors.append(row['stock'])
        ordered=[results[r['stock']] for r in source]
        for attempt in range(8):
            try:engine.write_csv(SUM/(day+'.csv'),ordered);break
            except PermissionError:
                if attempt==7:raise
                time.sleep(1)
        print('DAY',day,'stocks',len(ordered),'failed',len(errors),flush=True)
        if errors: raise RuntimeError(f'{day}: failed stocks {errors}; restart to resume')

if __name__=='__main__':main()

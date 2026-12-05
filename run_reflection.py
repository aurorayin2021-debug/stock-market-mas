"""Sequential 2021-02 reflection experiment using archived first-version reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import time

from agents import manager_agent, reflection_agent
from model_client import ModelClient, text_content
from run_analysts import _load_config, _write_new
from run_relation_manager_batch import _parse

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'output_summary'
OUT = ROOT / 'outputs' / 'analysts_with_reasons' / 'reflection_v1'
SUM = ROOT / 'output_summary' / 'reflection_v1'
FIRST = '2021-02-02'
LAST = '2021-02-26'
MANAGER_EXTRA = ('A reflection about a completed earlier prediction is supplied as historical context. '
                 'It is not an answer or outcome for the current prediction; consider it alongside the current reports.')

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()

def baseline_file(day):
    for suffix in ('_holiday_window.csv', '_three_day.csv', '_feb2021.csv', '.csv'):
        p = BASE / (day + suffix)
        if p.is_file(): return p
    raise FileNotFoundError(f'Missing baseline summary for {day}')

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def load_archive(row, day):
    """Verify summary reports against the saved analyst outputs, never rerun analysts."""
    from dataflows.analyst_cache import load_analyst_cache
    stock = row['stock']
    multi = (date.fromisoformat(day) - date.fromisoformat(row['previous_date'])).days > 1
    archived = ROOT / 'outputs/analysts_with_reasons'
    root = archived / 'feb2021_monday' if multi else archived
    cached, provenance = load_analyst_cache(root, stock, day)
    rp = root / stock / day / 'relation/0001.json'
    relation = json.loads(rp.read_text(encoding='utf-8'))
    if relation.get('stock') != stock or relation.get('prediction_date') != day:
        raise ValueError('Archived relation identity/date mismatch')
    reports = {**cached, 'relation': relation['result']}
    if json.loads(row['news_agent_output']) != reports['news'] or row['kline_agent_output'] != reports['kline'] or json.loads(row['relation_agent_output']) != reports['relation']:
        raise ValueError('Baseline summary differs from archived analyst outputs')
    return reports, provenance

def valid(row):
    return row.get('prediction', '').upper() in ('UP', 'DOWN') and row.get('direction', '').lower() in ('up', 'down', 'flat')

def historical_payload(row, reports):
    """Only historical anonymous evidence enters the reflection model."""
    return {'analyst_reports': reports,
            'manager_response': row['manager_agent_output'],
            'prediction': row['prediction'].upper(), 'actual_direction': row['direction'].upper()}

def checked_call(call, attempts=3):
    for i in range(attempts):
        try: return call()
        except Exception as exc:
            msg = str(exc)
            retryable = any(x in msg for x in ('HTTP 429','HTTP 500','HTTP 502','HTTP 503','HTTP 504','HTTP 520','HTTP 521','HTTP 522','IncompleteRead','RemoteDisconnected','连接模型 API 失败'))
            if not retryable or i + 1 == attempts: raise
            time.sleep(2 ** i)

def cached_call(path, signature, call, metadata=None):
    if path.is_file():
        item = json.loads(path.read_text(encoding='utf-8'))
        if item.get('signature') != signature or not item.get('response'):
            raise ValueError(f'Existing cache does not match current inputs: {path}')
        return item['response']
    answer = checked_call(call)
    if not isinstance(answer, str) or not answer.strip(): raise ValueError('Empty model response')
    _write_new(path, {'signature': signature, 'response': answer, **(metadata or {})})
    return answer

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        stream.write(buffer.getvalue())
    temp.replace(path)

def process(row, day, history, model, client):
    stock = row['stock']
    reports, provenance = load_archive(row, day)
    folder = OUT / stock / day
    provider = hashlib.sha256(client.base_url.encode()).hexdigest()
    if history:
        prev_day, prev_row, prev_reports = history
        assert prev_day < day
        past = historical_payload(prev_row, prev_reports)
        reflect_sig = digest({'past': past, 'prompt': reflection_agent.PROMPT, 'instruction': reflection_agent.INSTRUCTION, 'model': model, 'provider': provider})
        reflection = cached_call(folder / 'reflection' / '0001.json', reflect_sig,
            lambda: reflection_agent.analyze(past, client=client, model=model),
            {'source_date': prev_day, 'model': model, 'anonymous_input': past})
    else:
        prev_day = ''
        reflect_sig = ''
        reflection = ''
    payload = {**reports, 'reflection': reflection} if reflection else reports
    content = manager_agent.INSTRUCTION + (('\n\n' + MANAGER_EXTRA) if reflection else '') + '\n\n[Analyst reports]: ' + text_content(payload)
    manager_sig = digest({'current': reports, 'provenance': provenance, 'reflection': reflection,
                          'reflection_signature': reflect_sig, 'reflection_source_date': prev_day,
                          'prompt': manager_agent.PROMPT, 'instruction': manager_agent.INSTRUCTION,
                          'extra': MANAGER_EXTRA, 'model': model, 'provider': provider})
    def call_manager():
        value = client.complete(model=model, prompt=manager_agent.PROMPT, content=content)
        if _parse(value)[0] not in ('UP','DOWN','INSUFFICIENT'):
            raise ValueError('Invalid manager output')
        return value
    answer = cached_call(folder / 'manager' / '0001.json', manager_sig, call_manager,
                         {'model': model, 'reflection_source_date': prev_day,
                          'analyst_provenance': provenance, 'anonymous_input': payload})
    pred, reason = _parse(answer)
    if pred not in ('UP','DOWN','INSUFFICIENT'): raise ValueError('Invalid manager output')
    output = dict(row)
    output.update(prediction=pred, prediction_reason=reason, manager_agent_output=answer,
                  reflection_agent_output=reflection, reflection_source_date=prev_day, comparison='')
    if pred == 'INSUFFICIENT': output['prediction_status'] = 'abstained'
    elif row['direction'].lower() in ('up','down'):
        output['prediction_status'] = 'evaluated'
        output['comparison'] = 'correct' if pred.lower() == row['direction'].lower() else 'incorrect'
    elif row['direction'].lower() == 'flat': output['prediction_status'] = 'flat'
    else: output['prediction_status'] = 'missing_label'
    return output

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--through', default=LAST)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32: parser.error('workers must be between 1 and 32')
    date.fromisoformat(args.through)
    # Dates derive solely from recorded evaluation files; old 02-08 variants are not used.
    days = sorted({p.name[:10] for p in BASE.glob('2021-02-*.csv') if FIRST <= p.name[:10] <= min(args.through, LAST)})
    if not days or days[0] != FIRST: raise ValueError('Baseline seed date is missing')
    baseline = {d: read_csv(baseline_file(d)) for d in days}
    seed = baseline[FIRST]
    history = {}
    for row in seed:
        if valid(row): history[row['stock']] = (FIRST, row, load_archive(row, FIRST)[0])
    _load_config(); client = ModelClient.from_environment()
    for day in days[1:]:
        snapshot = history.copy()
        finished = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {}
            for row in baseline[day]:
                if row.get('source_coverage') != 'matched':
                    item = dict(row); item.update(prediction='', prediction_reason='', prediction_status='not_run', comparison='', manager_agent_output='', reflection_agent_output='', reflection_source_date='')
                    finished.append(item); continue
                jobs[pool.submit(process, row, day, snapshot.get(row['stock']), args.model, client)] = row
            failed = []
            for future in as_completed(jobs):
                row = jobs[future]
                try: finished.append(future.result())
                except Exception as exc:
                    item = dict(row); item.update(prediction='', prediction_reason=f'{type(exc).__name__}: {exc}', prediction_status='failed', comparison='', manager_agent_output='', reflection_agent_output='', reflection_source_date='')
                    finished.append(item); failed.append(row['stock'])
        by_stock = {r['stock']:r for r in finished}
        ordered = [by_stock[r['stock']] for r in baseline[day]]
        path = SUM / (day + '.csv'); write_csv(path, ordered)
        print(day, 'completed',len(ordered)-len(failed),'failed',len(failed),flush=True)
        if failed: raise RuntimeError(f'Cannot advance until this day is complete: {day}: {failed}')
        for row in ordered:
            if valid(row): history[row['stock']] = (day, row, load_archive(row, day)[0])

if __name__ == '__main__': main()

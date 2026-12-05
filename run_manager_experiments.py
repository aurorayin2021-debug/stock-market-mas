"""Run two independent, resumable manager experiments using saved analyst reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
import csv
from datetime import date
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile

from agents import manager_agent
from dataflows.analyst_cache import load_analyst_cache
from model_client import ModelClient, text_content
from run_analysts import _load_config, _write_new
from run_relation_manager_batch import _parse, _read_csv, _retry, price_digest, select_stocks

EXTRA = ('prediction', 'prediction_reason', 'prediction_status', 'comparison')


def manager_prompt(variant):
    prompt = manager_agent.PROMPT
    instruction = manager_agent.INSTRUCTION
    if variant == 'no_relation':
        old = "the news, candlestick, and cross-stock relationship analysts' reports"
        if old not in prompt: raise ValueError('Unexpected Manager prompt version.')
        prompt = prompt.replace(old, "the news and candlestick analysts' reports")
        lines = instruction.splitlines()
        if sum(line.startswith('3. Relationships:') for line in lines) != 1:
            raise ValueError('Unexpected Manager instruction version.')
        instruction = '\n'.join(line for line in lines if not line.startswith('3. Relationships:'))
        instruction = instruction.replace('from all three analysts', 'from both analysts')
    elif variant == 'standard_te':
        old = "the author's entropy-difference calculation; it is not standard transfer entropy"
        if old not in instruction: raise ValueError('Unexpected Manager instruction version.')
        instruction = instruction.replace(old, 'standard transfer entropy, measuring historical incremental information from the candidate given the target past')
    else:
        raise ValueError('Unknown experiment variant.')
    return prompt, instruction


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def signature(variant, model, client, cached, provenance, fingerprint):
    prompt, instruction = manager_prompt(variant)
    versions = {'runner': _hash(Path(__file__).read_bytes())}
    if variant == 'standard_te':
        from agents import standard_relation_agent
        import tools.standard_relation_tool as tool
        import skills.transfer_entropy.scripts.standard_transfer_entropy as calc
        for m in (standard_relation_agent, tool, calc):
            versions[m.__name__] = _hash(Path(m.__file__).read_bytes())
        versions['skill'] = _hash(standard_relation_agent.SKILL_PATH.read_bytes())
    metadata = {'variant':variant,'model':model,'provider':_hash(getattr(client,'base_url','').encode()),
                'prompt':prompt,'instruction':instruction,'cache':cached,'provenance':provenance,
                'price_digest':fingerprint if variant=='standard_te' else None,'versions':versions}
    return _hash(json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode('utf-8'))


def read_saved(path, stock, day, sig):
    data=json.loads(path.read_text(encoding='utf-8'))
    if (data.get('stock'),data.get('prediction_date'),data.get('signature')) != (stock,day,sig):
        raise ValueError('Saved result does not match this experiment: '+str(path))
    return data


def stage_path(root, stock, day, variant, role):
    return Path(root) / stock / day / f"{role}_{variant}" / "0001.json"


def process(stock, day, *, variant, data_root, cache_root, output_root, model, fingerprint, client):
    cached, provenance=load_analyst_cache(cache_root,stock,day)
    sig=signature(variant,model,client,cached,provenance,fingerprint)
    relation_file=stage_path(output_root,stock,day,variant,'relation')
    manager_file=stage_path(output_root,stock,day,variant,'manager')
    reports=dict(cached)
    if variant=='standard_te':
        from agents import standard_relation_agent
        price_root=Path(data_root)/'CMIN-Dataset/CMIN-US/price/raw'
        matches=[p for p in price_root.glob('*.csv') if p.stem.casefold()==stock.casefold()]
        if len(matches)!=1: raise ValueError('No unique matching price file.')
        if relation_file.exists():
            relation=read_saved(relation_file,stock,day,sig)['result']
        else:
            task={'stock':matches[0].stem,'price_root':str(price_root),'prediction_date':day,'estimator':'standard_te'}
            relation=_retry(lambda: standard_relation_agent.analyze_with_tool(task,client=client,model=model))
            _write_new(relation_file,{'stock':stock,'prediction_date':day,'signature':sig,'model':model,'result':relation})
        reports['relation']=relation
    if manager_file.exists(): return read_saved(manager_file,stock,day,sig)
    prompt,instruction=manager_prompt(variant)
    response=_retry(lambda: client.complete(model=model,prompt=prompt,content=instruction+'\n\n[Analyst reports]: '+text_content(reports)))
    pred,reason=_parse(response)
    result={'stock':stock,'prediction_date':day,'signature':sig,'model':model,'response':response,
            'prediction':pred,'reason':reason,'cache_provenance':provenance}
    _write_new(manager_file,result)
    return result


def validate_existing(out, cache_root, day, variant, model, fingerprint, client, eligible):
    for stock in eligible:
        r=stage_path(out,stock,day,variant,'relation')
        m=stage_path(out,stock,day,variant,'manager')
        if not r.exists() and not m.exists(): continue
        if variant=='no_relation' and r.exists(): raise ValueError('Unexpected Relation file in no-relation experiment.')
        if variant=='standard_te' and m.exists() and not r.exists(): raise ValueError('Missing saved Relation stage.')
        cached,provenance=load_analyst_cache(cache_root,stock,day)
        sig=signature(variant,model,client,cached,provenance,fingerprint)
        for p in (r,m):
            if p.exists(): read_saved(p,stock,day,sig)


def update_csv(path, fields, base, out, day, variant):
    rows=[dict(row) for row in base]
    stats={'completed':0,'evaluated':0,'correct':0,'abstained':0,'invalid':0}
    for row in rows:
        for k in EXTRA: row[k]=''
        p=stage_path(out,row['stock'],day,variant,'manager')
        if not p.is_file():
            row['prediction_status']='not_run' if row.get('source_coverage')!='matched' else 'pending'
            continue
        data=json.loads(p.read_text(encoding='utf-8'))
        if data.get('stock')!=row['stock'] or data.get('prediction_date')!=day: raise ValueError('Result/label mismatch.')
        pred,reason=_parse(data.get('response',''))
        row['prediction'],row['prediction_reason']=pred,reason
        stats['completed']+=1
        if pred=='INSUFFICIENT':
            row['prediction_status']='abstained';stats['abstained']+=1
        elif pred not in ('UP','DOWN'):
            row['prediction_status']='invalid';stats['invalid']+=1
        elif row.get('status')=='ok' and row.get('direction','').upper() in ('UP','DOWN'):
            row['prediction_status']='evaluated';stats['evaluated']+=1
            right=pred==row['direction'].upper()
            row['comparison']='correct' if right else 'incorrect';stats['correct']+=right
        else: row['prediction_status']='missing_label'
    stats['accuracy']=stats['correct']/stats['evaluated'] if stats['evaluated'] else None
    buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=fields,extrasaction='raise')
    writer.writeheader();writer.writerows(rows)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.experiment-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8-sig',newline='') as f:
            f.write(buf.getvalue());f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return stats


def main():
    p=argparse.ArgumentParser(description='Run a resumable independent Manager experiment.')
    p.add_argument('--date',required=True);p.add_argument('--variant',choices=['no_relation','standard_te'],required=True)
    p.add_argument('--stock');p.add_argument('--workers',type=int,default=8);p.add_argument('--model',default='deepseek-flash')
    p.add_argument('--data-root',default='data');p.add_argument('--cache-root',default='outputs/analysts_with_reasons')
    p.add_argument('--output-root',default='outputs/analysts_with_reasons')
    a=p.parse_args();day=date.fromisoformat(a.date).isoformat()
    if not 1<=a.workers<=32:p.error('workers must be between 1 and 32')
    fields,rows=_read_csv(Path(a.data_root)/'US/labels'/f'{day}.csv')
    if not set(EXTRA).issubset(fields):raise ValueError('Reference CSV is missing expected prediction columns.')
    all_stocks,selected=select_stocks(rows,a.stock)
    out=Path(a.output_root);out.mkdir(parents=True,exist_ok=True)
    fingerprint=price_digest(Path(a.data_root)/'CMIN-Dataset/CMIN-US/price/raw') if a.variant=='standard_te' else None
    _load_config();client=ModelClient.from_environment()
    validate_existing(out,a.cache_root,day,a.variant,a.model,fingerprint,client,all_stocks)
    csv_path=out/'_reports'/day/(a.variant+'.csv');stats=update_csv(csv_path,fields,rows,out,day,a.variant)
    print(f'{a.variant}: {len(selected)} selected; {stats["completed"]}/{len(all_stocks)} already completed.',flush=True)
    remaining=iter(selected);errors=0;stop=False
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={}
        def submit_next():
            stock=next(remaining,None)
            if stock is not None:
                f=pool.submit(process,stock,day,variant=a.variant,data_root=a.data_root,cache_root=a.cache_root,
                              output_root=out,model=a.model,fingerprint=fingerprint,client=client)
                futures[f]=stock
        for _ in range(a.workers):submit_next()
        while futures:
            ready,_=wait(futures,return_when=FIRST_COMPLETED)
            for f in ready:
                stock=futures.pop(f)
                try:
                    value=f.result();stats=update_csv(csv_path,fields,rows,out,day,a.variant)
                    print(f'{stock}: {value["prediction"] or "INVALID"}; completed {stats["completed"]}/{len(all_stocks)}',flush=True)
                except Exception as e:
                    errors+=1;msg=str(e);print(f'{stock}: FAILED {type(e).__name__}: {msg}',flush=True)
                    d=stage_path(out,stock,day,a.variant,'manager').parent;d.mkdir(parents=True,exist_ok=True)
                    with (d/'errors.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps({'error_type':type(e).__name__,'error':msg},ensure_ascii=False)+'\n')
                    if re.search(r'HTTP (401|402)\b',msg):stop=True
                if not stop:submit_next()
    stats=update_csv(csv_path,fields,rows,out,day,a.variant)
    print(json.dumps({'variant':a.variant,'selected':len(selected),'total_available':len(all_stocks),'errors':errors,**stats}),flush=True)


if __name__=='__main__':main()

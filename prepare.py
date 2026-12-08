"""Build the Amazon 2023 panel from the pinned MiniOneRec filtering implementation."""
from collections import defaultdict
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import urllib.request

UPSTREAM="0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1"
SOURCE_HASH="ed4084d3946de70d7c034e87f7d4241fccdfcbd92a1760984bea0ead337c6e46"
DATA=Path('work/data')

def atomic(path,obj,lines=False):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,delete=False) as f:
        if lines:
            for row in obj:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        else:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(f.name,path)

def upstream():
    dest=Path('work/upstream/amazon23_data_process.py')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        raw=urllib.request.urlopen(f'https://raw.githubusercontent.com/AkaliKong/MiniOneRec/{UPSTREAM}/data/amazon23_data_process.py',timeout=45).read()
        if hashlib.sha256(raw).hexdigest()!=SOURCE_HASH:raise ValueError("Upstream revision mismatch")
        tmp=dest.with_suffix('.tmp')
        tmp.write_bytes(raw);os.replace(tmp,dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest()!=SOURCE_HASH:raise ValueError("Source mismatch")
    spec=importlib.util.spec_from_file_location('upstream_amazon23',dest)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def panel(events,items):
    histories=defaultdict(list)
    for user,item,ts in events:
        histories[user].append((ts,item))
    rows=[]
    for user,interactions in histories.items():
        interactions.sort(key=lambda t:t[0])
        hist=[]
        from itertools import groupby
        for ts,group in groupby(interactions,key=lambda t:t[0]):
            targets=[i for _,i in group]
            if hist:
                rows.extend(dict(user=user,item=i,timestamp=ts,history=hist[-10:]) for i in targets)
            hist.extend(targets)
    rows.sort(key=lambda r:r['timestamp'])
    t1=rows[len(rows)*8//10]['timestamp']
    t2=rows[len(rows)*9//10]['timestamp']
    return {name:[r for r in rows if lo<=r['timestamp']<hi] for name,lo,hi in [('train',0,t1),('valid',t1,t2),('test',t2,2**63)]}

def main():
    if (DATA/'complete.json').exists() and json.loads((DATA/'complete.json').read_text()).get('time_unit')=='unix_milliseconds':return
    upstream_module=upstream()
    start=int(dt.datetime(2018,10,1,tzinfo=dt.timezone.utc).timestamp())
    end=int(dt.datetime(2023,9,1,tzinfo=dt.timezone.utc).timestamp())
    events=[];data=Path('work/assets/amazon')
    fname='Industrial_and_Scientific.jsonl'
    for line in (data/fname).open():
        row=json.loads(line);user=row.get('user_id');parent=row.get('parent_asin');ts=row.get('timestamp',0)//1000
        if user and parent and start<=ts<=end:
            events.append(dict(user_id=user,asin=parent,timestamp=ts,timestamp_ms=row['timestamp']))
    # Limit metadata kept in RAM to items present in eligible reviews.
    eligible={r['asin'] for r in events}
    meta={}
    for line in (data/('meta_'+fname)).open():
        row=json.loads(line);key=row.get('parent_asin')
        if key in eligible and row.get('title'):
            title=upstream_module.clean_text(row['title'])
            desc=row.get('description',[])
            meta[key]=(title,upstream_module.clean_text(" ".join(map(str,desc)) if isinstance(desc,list) else str(desc or '')))
    kept,_,_=upstream_module.k_core_filter_amazon23(events,{k:v[0] for k,v in meta.items() if v[0]},5,start,end)
    users={};products={};ev=[]
    for r in kept:
        i=products.setdefault(r['asin'],len(products))
        u=users.setdefault(r['user_id'],len(users))
        ev.append((u,i,r['timestamp_ms']))
    items=[dict(item=i,asin=k,title=meta[k][0],description=meta[k][1]) for k,i in products.items()]
    splits=panel(ev,items)
    train_items=sorted({i for r in splits['train'] for i in (*r['history'],r['item'])})
    atomic(DATA/'items.jsonl',items,True)
    for name,rows in splits.items():atomic(DATA/(name+'.jsonl'),rows,True)
    atomic(DATA/'train_items.json',train_items)
    tail=splits['train'][-20000:]
    summary=dict(users=len(users),items=len(items),train_catalog=len(train_items),time_unit='unix_milliseconds',
                 rl_train_tail=dict(count=len(tail),start_row=len(splits['train'])-len(tail),end_row_exclusive=len(splits['train']),
                                    timestamp_bounds=[tail[0]['timestamp'],tail[-1]['timestamp']],tie_break='stable row order within timestamp'),
                 records={k:len(v) for k,v in splits.items()},
                 bounds={k:[rows[0]['timestamp'],rows[-1]['timestamp']] for k,rows in splits.items()},upstream=UPSTREAM,
                 hash={p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in sorted(DATA.glob("*.jsonl"))})
    atomic('experiments/data_summary.json',summary)
    atomic(DATA/'complete.json',summary)
    print(summary['records'],flush=True)

if __name__=='__main__':main()

"""Frozen Qwen last-token pooling with disjoint rank shards and atomic reusable chunks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from prepare import atomic

ROOT=Path('work/embedding')

def tokenize_shard(tokenizer, texts, world):
    chunks=[texts[start:start+32] for start in range(0,len(texts),32)]
    if not chunks:
        return [], {'workers':0,'trials':[]}
    def encode(chunk):
        return tokenizer(chunk,truncation=True,max_length=512)['input_ids']
    def run(parts,workers):
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return [row for rows in executor.map(encode,parts) for row in rows]
    probe=chunks[:32]
    reference=run(probe,1)
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    cap=min(len(probe),max(1,available//world))
    trials=[]
    for workers in (1,2,4,8):
        if workers>cap:
            break
        timings=[]
        for _ in range(2):
            begin=time.monotonic()
            values=run(probe,workers)
            timings.append(time.monotonic()-begin)
            if values!=reference:
                raise ValueError('Tokenizer disagrees across CPU thread counts')
        trials.append(dict(workers=workers,items_s=len(reference)/float(np.median(timings))))
    fastest=max(trials,key=lambda row:row['items_s'])['workers']
    return reference+run(chunks[len(probe):],fastest),dict(workers=fastest,trials=trials)

def write_npz(p,**arrays):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(f.name,p)

def catalog_tokens(rank, world, smoke):
    source = Path('work/data/items.jsonl')
    raw = source.read_bytes()
    items = [json.loads(line) for line in raw.splitlines()]
    if smoke:
        items = items[:500]
    assert all(i == row['item'] for i, row in enumerate(items))
    group = list(range(rank, len(items), world))
    texts = [(items[i]['title'] + ' ' + items[i]['description']).strip() for i in group]
    model_path = Path('work/assets/embedding')
    tok = AutoTokenizer.from_pretrained(model_path, padding_side='left', local_files_only=True)
    signature = hashlib.sha256(raw).hexdigest()
    tokenizer_hash = hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    mode = 'smoke' if smoke else 'full'
    cache = ROOT / 'cpu-tokens-v1' / f'{signature}-{tokenizer_hash}' / f'{mode}-{rank}-{world}.json'
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache.is_file():
            saved = json.loads(cache.read_bytes())
            tokens, policy = saved['tokens'], saved['policy']
        else:
            tokens, policy = tokenize_shard(tok, texts, world)
            atomic(cache, dict(tokens=tokens, policy=policy))
        if len(tokens) != len(group):
            raise ValueError('Incomplete catalogue token cache')
    return group, texts, tok, tokens, policy


@torch.inference_mode()
def embed(rank,world,smoke):
    group,texts,tok,tokens,token_policy=catalog_tokens(rank,world,smoke)
    if not group:return
    mode=ROOT/('smoke' if smoke else 'full')
    model_path=Path('work/assets/embedding')
    token_ids=dict(zip(group,tokens))
    check=group[:min(32,len(group))]
    old=tok(texts[:len(check)],padding=True,truncation=True,max_length=512,return_tensors='pt')
    def padded(ids):
        return tok.pad({'input_ids':[token_ids[i] for i in ids]},padding=True,return_tensors='pt')
    new=padded(check)
    if set(new)!=set(old) or any(not torch.equal(new[k],old[k]) for k in old):
        raise ValueError('Batched CPU tokenization changed model inputs')
    lm=AutoModel.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
    def forward(ids):
        inp=padded(ids).to('cuda')
        h=lm(**inp,use_cache=False).last_hidden_state[:,-1,:].float()
        return torch.nn.functional.normalize(h,dim=1).cpu().numpy()
    # Warm memory paths before measuring throughput on identical chronological-independent rows.
    witness=group[:min(128,len(group))]
    if not witness: return
    forward(witness[:1])
    ref=None; trials=[]
    for size in [v for v in (1,4,8,16,32,64,128) if v<=len(witness)]:
        try:
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            out=np.concatenate([forward(witness[j:j+size]) for j in range(0,len(witness),size)])
            seconds=time.perf_counter()-start
            if ref is None:ref=out
            min_cos=float((out*ref).sum(1).min())
            trials.append(dict(size=size,items_s=len(witness)/seconds,min_cos=min_cos,peak_bytes=torch.cuda.max_memory_allocated()))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache();break
    batch=max((r for r in trials if r['min_cos']>=.999),key=lambda r:r['items_s'])['size']
    atomic(mode/f'rank-{rank}-policy.json',dict(trials=trials,batch=batch,tokenizer_cpu=token_policy))
    signature=hashlib.sha256((Path('work/data/complete.json').read_text()+Path('configs/hub-lock.json').read_text()).encode()).hexdigest()
    for j in range(0,len(group),128):
        ids=group[j:j+128]
        path=mode/f'rank-{rank}-{world}-{j}.npz'
        if not path.exists():
            chunks=[]
            k=0
            while k<len(ids):
                sub=ids[k:k+batch]
                try: vec=forward(sub)
                except torch.cuda.OutOfMemoryError:
                    if batch==1:raise
                    batch=max(1,batch//2);torch.cuda.empty_cache();continue
                chunks.append(vec);k+=len(sub)
            write_npz(path,ids=ids,embedding=np.vstack(chunks),signature=signature)
        with np.load(path) as f:
            v=f['embedding']
            if not np.array_equal(f['ids'],ids) or str(f['signature'])!=signature or not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4):
                raise RuntimeError(f"Stale or invalid embedding {path}")
        atomic(mode/f'rank-{rank}-progress.json',dict(stage='embedding',done=min(j+128,len(group)),total=len(group),updated=time.time()))
    atomic(mode/f'rank-{rank}-done.json',dict(world=world,n=len(group),signature=signature))

def merge(world):
    folder=ROOT/'full'
    items=sum(1 for _ in Path('work/data/items.jsonl').open())
    output=None;seen=np.zeros(items,bool)
    signature=hashlib.sha256((Path('work/data/complete.json').read_text()+Path('configs/hub-lock.json').read_text()).encode()).hexdigest()
    for r in range(world):
        q=json.loads((folder/f'rank-{r}-done.json').read_text())
        if q['world']!=world or q['signature']!=signature:raise ValueError('Wrong rank receipt')
        for f in folder.glob(f'rank-{r}-{world}-*.npz'):
            with np.load(f) as d:
                ids=d['ids']; vec=d['embedding']
                if np.any(ids%world!=r) or seen[ids].any() or str(d['signature'])!=signature:raise ValueError("Duplicate or stale shard")
                if output is None:output=np.zeros((items,vec.shape[1]),np.float32)
                output[ids]=vec;seen[ids]=True
    if not seen.all():raise RuntimeError("Incomplete item coverage")
    write_npz(ROOT/'catalog.npz',embedding=output,signature=signature)
    atomic('experiments/embedding_summary.json',dict(n=items,dim=output.shape[1],model_revision='5cf2132abc99cad020ac570b19d031efec650f2b',
        rank_policies=[json.loads((folder/f'rank-{r}-policy.json').read_text()) for r in range(world)],signature=signature))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['embed','merge','tokenize']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    if args.mode=='merge':merge(args.world)
    elif args.mode=='tokenize':
        group,_,_,_,policy=catalog_tokens(args.rank,args.world,args.smoke)
        print(json.dumps(dict(rank=args.rank,world=args.world,items=len(group),policy=policy)),flush=True)
    else:embed(args.rank,args.world,args.smoke)

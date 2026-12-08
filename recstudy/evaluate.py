"""Score disjoint user requests per GPU and validate coverage before publishing aggregates."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.distributed as dist
from .data import Corpus,fingerprint,read,stage,write
from .search import Trie,tree_scores
from .train import directory,initialize,rank,world,setup,sync,weight_digest

KS=(3,5,10,50,100,200,500)

def score_row(lm,trie,prompt,target,chunk,*,audit=False):
    scores=tree_scores(lm,trie,prompt,chunk=chunk)
    ids=np.arange(len(scores))
    position=int(1+(scores>scores[target]).sum()+((scores==scores[target])&(ids<target)).sum())
    beam=tree_scores(lm,trie,prompt,width=50)
    bpos=np.flatnonzero(beam==target)
    cc=int(((beam<0)|(beam>=len(ids))).sum()+len(beam)-len(set(beam)))
    result = position, int(1+bpos[0]) if len(bpos) else len(scores)+1, cc
    if audit:
        import hashlib
        return result, hashlib.sha256(scores.tobytes() + beam.tobytes()).hexdigest()
    return result

def verify_inputs(folder,arm,train):
    identity=dict(weights_sha256=weight_digest(folder/"weights"),input_sha256=fingerprint(arm))
    if (identity["weights_sha256"]!=train["weights_sha256"] or identity["input_sha256"]!=train["dataset_sha256"]):
        raise ValueError("Input catalogue or frozen checkpoint differs from the training receipt")
    saved=folder/"evaluation-input.json"
    if saved.exists() and read(saved)!=identity:raise ValueError("Different checkpoint in evaluation cache")
    write(saved,identity)


@torch.inference_mode()
def choose_chunk(folder,device,lm,trie,data):
    tune=folder/f"chunk-{device}.json"
    if tune.exists():chunk=read(tune)["chosen"]
    else:
        sample=data.queries["valid"][0];p=data.prompt(sample);rates={};gold=None
        for size in (32,64,128,256,512,16,8,4,2,1):
            if gold is not None and size<32:break
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize();t=time.monotonic()
            try:
                scores=tree_scores(lm,trie,p,chunk=size)
                time_spent=time.monotonic()-t
                order=np.argsort(-scores,kind="stable")
                if gold is None:gold=order
                rates[size]=dict(seconds=time_spent,rank_match=bool(np.array_equal(order,gold)),
                                 peak_bytes=torch.cuda.max_memory_allocated())
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if gold is not None:break
                continue
        chosen=[k for k in rates if rates[k]["rank_match"]]
        if not chosen:raise RuntimeError("No viable exact inference chunk size")
        chunk=min(chosen,key=lambda k:rates[k]["seconds"])
        write(tune,dict(chosen=chunk,trials=rates))
    return chunk


def publish(folder,arm,train,split_name,split,catalogue_size):
    parts=folder/"requests"; total=len(split)
    scores=[]
    if len(list(parts.glob("*.json")))!=total:raise ValueError("Shard coverage mismatch")
    for i,q in enumerate(split):
        r=read(parts/f"{i:07d}.json")
        if (r["request"],r["user"],r["target"])!=(i,q["user"],q["item"]):raise ValueError("Request identity mismatch")
        scores.append(r)
    pos=np.asarray([v["rank"] for v in scores]);bp=np.asarray([v["beam_rank"] for v in scores])
    def ndcg(x,k):return float(np.mean((x<=k)/np.log2(x+1)))
    result=dict(n=total,users=len(set(x["user"] for x in scores)),cc=sum(x["cc"] for x in scores),
         exact={**{f"hit{k}":float(np.mean(pos<=k)) for k in KS},"ndcg10":ndcg(pos,10)},
         beam50={**{f"hr{k}":float(np.mean(bp<=k)) for k in (5,10,20)},
                 **{f"ndcg{k}":ndcg(bp,k) for k in (5,10,20)}},
         training=train,split=split_name,full_catalogue=catalogue_size,input_sha256=fingerprint(arm),complete=True)
    if result["cc"]!=0:raise ValueError("Illegal decoded catalogue item")
    write(folder/"evaluation.json",result)


@torch.inference_mode()
def evaluate(arm,seed,smoke):
    folder=directory(arm,seed,smoke)
    if (folder/"evaluation.json").exists():return
    train=read(folder/"trained.json")
    if rank()==0:verify_inputs(folder,arm,train)
    sync()
    lm,tok=setup(folder/"weights",arm);lm.eval()
    data=Corpus(tok,arm);trie=Trie(data.paths,tok.eos_token_id)
    split_name="valid" if smoke else "test"
    split=data.queries[split_name]
    if smoke:split=split[:min(4,len(split))]
    # Tune parent-node chunking only on native validation requests. All catalogue items must retain their ranks.
    chunk=choose_chunk(folder,rank(),lm,trie,data)
    parts=folder/"requests";parts.mkdir(exist_ok=True)
    total=len(split);begin=time.monotonic();processed=0
    for i in range(rank(),total,world()):
        dest=parts/f"{i:07d}.json"
        row=split[i]
        if not dest.is_file():
            prompt=data.prompt(row)
            while True:
                try:
                    pos,bpos,cc=score_row(lm,trie,prompt,row["item"],chunk)
                    break
                except torch.cuda.OutOfMemoryError:
                    if chunk<=1:raise
                    chunk=max(1,chunk//2);torch.cuda.empty_cache()
            write(dest,dict(request=i,user=row["user"],target=row["item"],rank=pos,beam_rank=bpos,cc=cc))
            processed+=1
        if i%max(1,10*world())==rank():
            stage(f"{arm} {seed} {'smoke' if smoke else 'test'} exact + beam50",len(list(parts.glob("*.json"))),total,
                  rank0_new_requests_per_s=processed/max(1e-8,time.monotonic()-begin))
    sync()
    if rank()==0:
        publish(folder,arm,train,split_name,split,len(data.paths))
    sync()

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("arm");ap.add_argument("seed",type=int);ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args();initialize()
    try:evaluate(a.arm,a.seed,a.smoke)
    finally:
        if world()>1:dist.destroy_process_group()

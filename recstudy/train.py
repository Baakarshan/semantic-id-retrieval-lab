"""Full-parameter SFT and paired, one-epoch GRPO trials."""
import argparse
import hashlib
from contextlib import nullcontext
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from transformers import AutoModelForCausalLM,AutoTokenizer
from .data import Corpus, CUTOFF, MAX_NEW_TOKENS, SFT_ARMS, fingerprint, quantizer_for, read, recent_requests, sid_file, stage, write
from .search import Trie,rewards,tree_scores

BASE=Path("work/assets/base")
SEEDS=(42,2024,2025)

def rank():return int(os.environ.get("RANK",0))
def world():return int(os.environ.get("WORLD_SIZE",1))
def sync():
    if world()>1:dist.barrier()
def initialize():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK",0)))
    if world()>1:dist.init_process_group("nccl")
    torch.backends.cuda.matmul.allow_tf32=True

def scalar(value):
    x=torch.tensor(value,dtype=torch.float64,device="cuda")
    if world()>1:dist.all_reduce(x)
    return x.cpu().numpy()

def setup(source,arm,train=False):
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    lm=AutoModelForCausalLM.from_pretrained(source,local_files_only=True,dtype=torch.float32 if train else torch.bfloat16,attn_implementation="sdpa")
    if lm.config.hidden_size != 896 or lm.config.num_hidden_layers != 24:
        raise ValueError("Expected Qwen2.5-0.5B Base architecture")
    symbols=sorted({s for path in read(sid_file(arm)) for s in path}
                   | {f"<{level}_{k}>" for level in "abc" for k in range(256)})
    added=tok.add_tokens(symbols,special_tokens=False)
    if added or len(tok)>lm.config.vocab_size:
        lm.resize_token_embeddings(max(len(tok),lm.config.vocab_size),mean_resizing=False)
    if tok.eos_token_id is None:raise ValueError("EOS required")
    lm.to("cuda")
    if train:lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    return lm,tok

class Policy(nn.Module):
    def __init__(self,lm,eos):
        super().__init__();self.lm=lm;self.eos=eos
    def forward(self,examples):
        # Teacher-force all real target and EOS positions; prompt and padding have no supervised loss.
        seqs=[p+t+[self.eos] for p,t in examples]
        length=max(map(len,seqs))-1
        ids=torch.full((len(seqs),length),self.eos,device=self.lm.device,dtype=torch.long)
        mask=torch.zeros_like(ids);row=[];pos=[];label=[]
        spans=[]
        for i,(s,(p,t)) in enumerate(zip(seqs,examples)):
            ids[i,:len(s)-1]=torch.tensor(s[:-1],device=ids.device)
            mask[i,:len(s)-1]=1
            for j in range(len(p),len(s)):
                row.append(i);pos.append(j-1);label.append(s[j])
            spans.append(len(t)+1)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=ids.device.type=="cuda"):
            hidden=self.lm.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
            logits=self.lm.lm_head(hidden[row,pos]).float()
        lp=-nn.functional.cross_entropy(logits,torch.tensor(label,device=ids.device),reduction="none")
        return lp,spans

def checkpoint(path,payload):
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp)
    with tmp.open("rb") as f:os.fsync(f.fileno())
    os.replace(tmp,path)

def export(path,lm,tok):
    """An immutable directory is committed by the run receipt after this rename."""
    tmp=path.with_name(path.name+".writing")
    if tmp.exists():shutil.rmtree(tmp)
    cpu={k:v.detach().to("cpu",dtype=torch.bfloat16) if v.is_floating_point() else v.cpu() for k,v in lm.state_dict().items()}
    lm.save_pretrained(tmp,state_dict=cpu,safe_serialization=True)
    tok.save_pretrained(tmp)
    previous=path.with_name(path.name+".previous")
    if previous.exists() and not path.exists():
        os.replace(previous,path)
    if previous.exists():shutil.rmtree(previous)
    if path.exists():os.replace(path,previous)
    os.replace(tmp,path)
    if previous.exists():shutil.rmtree(previous)

def weight_digest(directory):
    shards=sorted(directory.glob("*.safetensors"))
    if not shards:raise FileNotFoundError(f"No safetensors in {directory}")
    digest=hashlib.sha256()
    for shard in shards:
        digest.update(shard.name.encode())
        with shard.open("rb") as f:
            digest.update(hashlib.file_digest(f,"sha256").digest())
    return digest.hexdigest()

def directory(arm,seed,smoke):
    return Path("work")/("smoke-trials" if smoke else "trials")/(arm if arm in SFT_ARMS else f"{arm}-{seed}")

def validate(policy,examples):
    value=0.;n=0
    with torch.inference_mode():
        for i in range(rank()*8,len(examples),8*world()):
            p,_=policy(examples[i:i+8]);value-=float(p.sum());n+=len(p)
    a,b=scalar([value,n]);return float(a/b)

def grpo_terms(policy,ref,trie,data,row,seed,anchor):
    p=data.prompt(row)
    lm=policy.module.lm if hasattr(policy,"module") else policy.lm
    lm.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        pool=tree_scores(lm,trie,p,width=16)
    lm.train()
    selected,counts=trie.anchors(pool,np.random.default_rng(seed)) if anchor else ([],[0,0])
    examples=[(p,data.paths[int(i)]) for i in [*pool,*selected]]
    with torch.no_grad():
        base,lens=ref(examples)
    current,_=policy(examples)
    candidates=current.split(lens);prior=base.split(lens)
    r=torch.tensor(rewards(pool,row["item"]),device=current.device)
    adv=(r-r.mean())/(r.std(unbiased=False)+1e-6)
    old=current.detach()
    # One policy update per fresh rollout. Clipping has no effect at its initial ratio of one.
    ratio=(current-old).exp().split(lens)
    losses=[]
    for i in range(len(pool)):
        kl_ratio=prior[i]-candidates[i]
        kl=kl_ratio.exp()-kl_ratio-1
        surrogate=torch.minimum(ratio[i]*adv[i],ratio[i].clamp(.8,1.2)*adv[i])
        losses.append((-surrogate+.001*kl).mean())
    loss=torch.stack(losses).mean()
    if selected:
        q=torch.stack([x.sum() for x in candidates[len(pool):]]).log_softmax(0)
        q0=torch.stack([x.sum() for x in prior[len(pool):]]).log_softmax(0)
        loss=loss+.1*(q0.exp()*(q0-q)).sum()
    return loss,[int(row["item"] in pool),*counts]

def choose_microbatch(policy,examples,folder,batch):
    """Compare equal-size gradient workloads before attaching the collective DDP hooks."""
    path=folder/"sft-microbatch.json"
    if path.exists():
        return read(path)["microbatch"]
    width=batch//world()
    sample=(examples.longest(width) if hasattr(examples,'longest') else
            sorted(examples,key=lambda row:(len(row[0])+len(row[1]),len(row[1])),reverse=True)[:width])
    if len(sample)<width:sample=(sample*width)[:width]
    results=[]
    reserve=sum(p.numel()*p.element_size() for p in policy.parameters())*(2+int(world()>1))
    policy.train()
    for micro in [value for value in (1,2,4,8,16,32,64) if value<=width]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        begin=time.monotonic()
        try:
            for i in range(0,width,micro):
                lp,_=policy(sample[i:i+micro])
                (-lp.sum()/width).backward()
                del lp
            torch.cuda.synchronize()
            elapsed=time.monotonic()-begin
            free,capacity=torch.cuda.mem_get_info()
            # The allocator can reclaim unused cached blocks. Reserve for Adam moments and DDP buckets.
            peak=torch.cuda.max_memory_allocated()
            available=free+torch.cuda.memory_reserved()-peak
            if available<reserve+capacity*.03:elapsed=float("inf")
        except torch.cuda.OutOfMemoryError:
            elapsed=float("inf")
        policy.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        worst=torch.tensor(elapsed,device="cuda",dtype=torch.float64)
        if world()>1:dist.all_reduce(worst,op=dist.ReduceOp.MAX)
        seconds=float(worst)
        results.append(dict(micro=micro,seconds=seconds if math.isfinite(seconds) else None))
    viable=[r for r in results if r["seconds"] is not None]
    if not viable:raise RuntimeError("SFT gradient workload cannot fit with optimizer and DDP headroom")
    chosen=min(viable,key=lambda r:r["seconds"])["micro"]
    if rank()==0:write(path,dict(microbatch=chosen,timings=results,workload=width))
    sync()
    return chosen

def train(arm,seed,smoke):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    folder=directory(arm,seed,smoke)
    folder.mkdir(exist_ok=True,parents=True)
    if rank()==0:
        previous=folder/"weights.previous"
        if previous.is_dir() and not (folder/"weights").exists():os.replace(previous,folder/"weights")
        if (folder/"trained.json").exists() and (folder/"weights/config.json").exists():
            (folder/"resume.pt").unlink(missing_ok=True)
    sync()
    if (folder/"trained.json").is_file() and ((folder/"weights/config.json").is_file() or (folder/"evaluation.json").is_file()):return
    sft=arm in SFT_ARMS
    source=BASE if sft else directory("sft",42,smoke)/"weights"
    starting_hash=[weight_digest(source) if rank()==0 else None]
    if world()>1:dist.broadcast_object_list(starting_hash,src=0)
    lm,tok=setup(source,arm,True)
    if not sft and float(getattr(lm.config,"attention_dropout",0))!=0:
        raise ValueError("Fresh rollout likelihood requires zero attention dropout")
    data=Corpus(tok,arm)
    policy=Policy(lm,tok.eos_token_id)
    ref=None
    if not sft:
        frozen,_=setup(source,arm)
        ref=Policy(frozen.eval().requires_grad_(False),tok.eos_token_id)
    trie=Trie(data.paths,tok.eos_token_id)
    if trie.max_depth > MAX_NEW_TOKENS:
        raise ValueError("Trie exceeds rollout token limit")
    examples=data.sft_examples() if sft else recent_requests(data.queries["train"])
    training_window=None if sft else dict(count=len(examples),first=examples[0]["timestamp"],last=examples[-1]["timestamp"])
    validation_rows=data.queries["valid"][:32] if smoke else data.queries["valid"]
    val=[(data.prompt(r),data.paths[r["item"]]) for r in validation_rows] if sft or smoke else []
    if smoke:
        indices=np.random.default_rng(seed).choice(len(examples),min(len(examples),500),replace=False)
        examples=[examples[int(i)] for i in indices]
    batch=(min(4,len(examples)) if sft else 1) if smoke else (128 if sft else 32)
    if batch%world():raise ValueError("Incompatible effective batch and DDP world size")
    maximum_micro=choose_microbatch(policy,examples,folder,batch) if sft else 1
    ddp=nn.parallel.DistributedDataParallel(policy,device_ids=[torch.cuda.current_device()],broadcast_buffers=False,gradient_as_bucket_view=True) if world()>1 else policy
    steps=math.ceil(len(examples)/batch)
    total=100 if smoke else steps*(4 if sft else 1)
    lr=.0003 if sft else .00001
    optimizer=torch.optim.AdamW(policy.parameters(),lr=lr,fused=True)
    data_hash=fingerprint(arm)
    signature=f"{data_hash}/{starting_hash[0]}/{arm}/{seed}/{batch}/{total}/v4"
    ck=folder/"resume.pt"
    start=0;best=float("inf");stale=0;trace=[];counts=np.zeros(3);observed=[]
    previous_seconds=0.
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        if state["signature"]!=signature:raise ValueError("Checkpoint protocol changed")
        policy.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        start,best,stale,trace,observed,count_list=state["runtime"];counts=np.array(count_list)
        previous_seconds=state.get("train_seconds",0.)
        del state
    begin=time.monotonic()
    current_epoch=-1
    lm.train()
    for step in range(start,total if smoke or not sft or stale<3 else start):
        epoch=step//steps
        if current_epoch!=epoch:
            order=np.random.default_rng(seed+epoch).permutation(len(examples))
            current_epoch=epoch
        # Each real query is consumed exactly once per epoch, including the final ragged DDP batch.
        batch_ids=order[(step%steps)*batch:((step%steps)+1)*batch]
        if smoke and not len(batch_ids):raise RuntimeError("Empty smoke batch")
        local=batch_ids[rank()::world()]
        micro=min(maximum_micro,max(1,math.ceil(len(batch_ids)/world())))
        pieces=max(1,math.ceil(math.ceil(len(batch_ids)/world())/micro)) if sft else math.ceil(len(batch_ids)/world())
        if sft:
            denom=sum(len(examples[int(i)][1])+1 for i in batch_ids)
        optimizer.zero_grad(set_to_none=True)
        loss_value=0.;batch_counts=np.zeros(3)
        for j in range(pieces):
            sub=local[j*micro:(j+1)*micro]
            # All ranks execute the same number of DDP backwards on a partial global batch.
            dummy=not len(sub)
            part=sub if not dummy else batch_ids[:1]
            with (ddp.no_sync() if world()>1 and j+1<pieces else nullcontext()):
                if sft:
                    lp,_=ddp([examples[int(i)] for i in part])
                    loss=-lp.sum()*world()/denom
                else:
                    i=int(part[0]);loss,diagnostic=grpo_terms(ddp,ref,trie,data,examples[i],seed*10**6+i,arm=="anchor")
                    loss=loss*world()/len(batch_ids)
                    if not dummy:batch_counts+=diagnostic
                if dummy:loss=loss*0
                if not torch.isfinite(loss):raise FloatingPointError(f"{arm} nonfinite loss at {step}")
                loss.backward()
                loss_value+=float(loss.detach())
        grad=nn.utils.clip_grad_norm_(policy.parameters(),1. if sft else .3,error_if_nonfinite=True)
        if sft:
            for g in optimizer.param_groups:g["lr"]=lr*.5*(1+math.cos(math.pi*step/total))
        optimizer.step()
        cur=scalar([loss_value,*batch_counts])
        counts+=cur[1:];observed.append(float(cur[0]/world()))
        end=step+1
        measuring=(sft and (end%steps==0 or end==total)) or (smoke and end in (1,100))
        if measuring:
            lm.eval();vl=validate(policy,val)
            trace.append(dict(step=end,validation_nll=vl))
            if vl<best:
                best=vl;stale=0
                if rank()==0 and sft:export(folder/"weights",lm,tok)
            elif sft:stale+=1
            if sft:lm.train()
        stop=sft and not smoke and stale>=3
        if end%100==0 or end==total or measuring or stop:
            if rank()==0:
                checkpoint(ck,dict(signature=signature,model=policy.state_dict(),optimizer=optimizer.state_dict(),
                                   train_seconds=previous_seconds+time.monotonic()-begin,
                                   runtime=(end,best,stale,trace,observed,counts.tolist())))
            sync()
        if end%5==0 or end==1:
            stage(f"{arm} {seed} {'smoke' if smoke else 'train'}",end,total,
                  loss=observed[-1],grad=float(grad),updates_per_second=(end-start)/max(.001,time.monotonic()-begin))
        if stop:break
    if rank()==0:
        if not sft:export(folder/"weights",lm,tok)
        info=dict(arm=arm,seed=seed,smoke=smoke,steps=len(observed),world=world(),batch=batch,microbatch=maximum_micro,
                  finite=bool(np.isfinite(observed).all()),loss_first=float(np.mean(observed[:10])),
                  loss_last=float(np.mean(observed[-10:])),validation=trace,rollout_hits=int(counts[0]),
                  anchor_neighbors_l12=int(counts[1]),anchor_neighbors_l1=int(counts[2]),dataset_sha256=data_hash,
                  starting_weights_sha256=starting_hash[0],weights_sha256=weight_digest(folder/"weights"),
                  base="Qwen/Qwen2.5-0.5B",quantizer=quantizer_for(arm),training_window=training_window,
                  train_examples=len(examples),cutoff=CUTOFF,max_epochs=4 if sft else 1,max_new_tokens=MAX_NEW_TOKENS,
                  sid_sha256=hashlib.sha256(sid_file(arm).read_bytes()).hexdigest(),
                  wall_seconds_session=time.monotonic()-begin,wall_seconds=previous_seconds+time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
        if smoke and sft and not info["loss_last"]<info["loss_first"]:
            write(folder/"smoke-loss-failure.json",info)
            raise RuntimeError("SFT smoke loss failed to decrease over 100 updates")
        write(folder/"trained.json",info)
        ck.unlink(missing_ok=True)
    sync()

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("arm",choices=[*SFT_ARMS,"grpo","anchor"]);args.add_argument("seed",type=int)
    args.add_argument("--smoke",action="store_true")
    a=args.parse_args();initialize()
    try:train(a.arm,a.seed,a.smoke)
    finally:
        if world()>1:dist.destroy_process_group()

"""Durable dependency-aware dispatcher for the CF exposure protocol."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

from recstudy.data import write

PYTHON = sys.executable
STATE = Path('work/cf')
DOMAINS = ('balanced', 'rqvae', 'rqkmeans_plus', 'flash')
SEEDS = (42, 43, 44)


@dataclass
class Task:
    key: str
    command: list
    result: Path
    parents: tuple
    cards: int


def plan(cards):
    tasks = []
    def add(key, args, result, parents=(), n=0):
        tasks.append(Task(key, [PYTHON, *args], Path(result), tuple(parents), n))
        return key
    def module(name, *args):
        return ['-u','-m',name, *map(str,args)]
    data = add('data',module('cfindex.panel'),'work/data/complete.json')
    upstream=add('sources',module('cfindex.sources'),'work/cf/sources-ready.json')
    cf=add('sasrec',module('cfstudy.collaborative'),'experiments/cf/sasrec.json',[data],1)
    embed=[]
    for i in range(cards):
        embed.append(add(f'embed-{i}',module('cfindex.embedding','run','--rank',i,'--world',cards),f'work/cf/receipts/embed-{i}.json',[data],1))
    merge=add('merge-embedding',module('cfindex.embedding','merge'),'experiments/embedding_summary.json',embed)
    books=[]
    for q in DOMAINS:
        deps=[merge,upstream]
        if q=='rqkmeans_plus': deps.append('index-balanced')
        books.append(add('index-'+q,module('cfindex.codebooks',q),f'work/quant/full/{q}/metrics.json',deps,int(q in ('rqvae','rqkmeans_plus'))))
    gate=add('index-gate',module('cfindex.codebooks','gate'),'experiments/upstream-gate.json',books)
    def training(arm,seed,smoke,parents,n):
        key=('smoke-' if smoke else 'train-')+f'{arm}-{seed}'
        args=['-u','-m','torch.distributed.run','--nnodes=1','--master-addr=127.0.0.1',f'--master-port={29600+len(tasks)}',f'--nproc-per-node={n}','--module','cfstudy.train',arm,str(seed)]
        if smoke: args.append('--smoke')
        return add(key,args,STATE/('smoke' if smoke else 'runs')/f'{arm}-{seed}'/'trained.json',parents,n)
    smoke=training('sft-balanced',42,True,[gate],min(cards,2))
    rl_smoke=[training('raw',s,True,[smoke,cf],min(cards,2)) for s in (42,43)]
    accept=add('accept',module('cfstudy.acceptance'),'experiments/cf/acceptance.json',rl_smoke)
    sfts={arm:training(arm,42,False,[accept],min(cards,2)) for arm in ('sft-balanced','sft-rqvae')}
    trained=[(a,42,t) for a,t in sfts.items()]
    for arm in ('raw','centered','rule','std'):
        for seed in SEEDS:
            trained.append((arm,seed,training(arm,seed,False,[sfts['sft-balanced'],cf],min(cards,2))))
    evaluations=[]
    for a,s,t in trained:
        for i in range(cards):
            evaluations.append(add(f'eval-{a}-{s}-{i}',module('cfstudy.evaluation','--arm',a,'--seed',s,'--shard',i,'--shards',cards),f'work/cf-eval/{a}-{s}/shard-{i:03d}/done.json',[t],1))
    report=add('report',module('cfstudy.report','--shards',cards,'--workers',min(12,len(os.sched_getaffinity(0)))),'work/cf/receipts/report.json',evaluations)
    add('backup-stop',module('cfstudy.finish'),'work/cf/receipts/backup-stop.json',[report])
    return tasks


def gpu_sample():
    r=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True,timeout=8)
    return {i:(float(u),float(f)) for i,u,f in (s.replace(' ','').split(',') for s in r.splitlines())}


def launch(task, ids, cores):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,ids)),PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(Path('work/hf').resolve()),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS=str(cores),MKL_NUM_THREADS=str(cores),OPENBLAS_NUM_THREADS=str(cores))
    log=Path('logs')/(task.key+'.log')
    with log.open('a') as out:
        proc=subprocess.Popen(task.command,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    return proc,ids,str(log)


def ready(task):
    if not task.result.is_file(): return False
    rec=json.loads(task.result.read_text())
    if task.key in ('index-gate','accept') and rec.get('passed') is not True:
        raise RuntimeError(f'{task.key} gate failed: {task.result}')
    if task.key=='report' and not Path('experiments/cf-exposure/summary.json').is_file(): return False
    return True


def run(cards):
    tasks=plan(cards)
    active={}
    finished=set()
    retries={}
    samples=[]
    issued={}
    def state(status, message='', **extra):
        write(STATE/'queue.json',dict(status=status,message=message,updated=time.time(),done=sorted(finished),total=len(tasks),active=[dict(id=k,cards=v[1],log=v[2],pid=v[0].pid) for k,v in active.items()],**extra))
    def terminating(sig,_): raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,terminating)
    try:
        if len(gpu_sample())!=cards:
            raise RuntimeError('Physical GPU count does not match the requested topology')
        for t in tasks:
            if ready(t): finished.add(t.key)
        while len(finished)<len(tasks):
            now=time.time()
            for t in tasks:
                if t.key not in active: continue
                p,ids,log=active[t.key]
                code=p.poll()
                if code is None: continue
                del active[t.key]
                if code==0:
                    if t.key.startswith('embed-') or t.key in ('sources','report','backup-stop'):
                        write(t.result,dict(exit_code=0,finished=now))
                    if not ready(t): raise RuntimeError(f'{t.key}: missing completion receipt ({log})')
                    finished.add(t.key)
                else:
                    retries[t.key]=retries.get(t.key,0)+1
                    if retries[t.key]>2 or t.key in ('index-gate','accept'):
                        raise RuntimeError(f'{t.key} exited {code}. See {log}')
                    issued[t.key]=now+min(120,15*2**retries[t.key])
            busy={i for p,ids,log in active.values() for i in ids}
            try:
                gpu=gpu_sample()
            except (subprocess.SubprocessError,ValueError):
                gpu={}
            if gpu:
                samples=[s for s in samples if now-s['t']<300]+[dict(t=now,gpu={i:v[0] for i,v in gpu.items()})]
                write(STATE/'telemetry.json',dict(samples=samples))
            available=[i for i in range(cards) if i not in busy and str(i) in gpu and gpu[str(i)][1]>8*1024]
            for t in tasks:
                if t.key in active or t.key in finished or issued.get(t.key,0)>now or not set(t.parents)<=finished: continue
                if len(available)<t.cards: continue
                if t.key=='sasrec' and subprocess.run(['tmux','has-session','-t','=cf-sasrec'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
                    if ready(t):finished.add(t.key)
                    continue
                ids=available[:t.cards]
                del available[:t.cards]
                cores=max(1,min(8,len(os.sched_getaffinity(0))//max(1,cards)))
                active[t.key]=launch(t,ids,cores)
            state('运行中')
            if len(finished)<len(tasks): time.sleep(8)
        state('完成')
    except BaseException as e:
        state('暂停',error=str(e) or type(e).__name__)
        raise
    finally:
        for p,ids,log in active.values():
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--gpus',type=int,default=4,choices=(1,2,4));args=cli.parse_args()
    STATE.mkdir(parents=True,exist_ok=True);Path('logs').mkdir(exist_ok=True)
    with (STATE/'dispatch.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.gpus)

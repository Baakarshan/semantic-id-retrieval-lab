"""Verify all evaluation shards and publish paired user-cluster estimates."""
import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import os
import tempfile
from pathlib import Path

import numpy as np

from recstudy.data import read, rows, write

ARMS = ('sft-balanced','sft-rqvae','rule','raw','centered','std')
SEEDS = (42,43,44)
KEYS = [(arm, seed) for arm in ARMS for seed in ((42,) if arm.startswith('sft-') else SEEDS)]
METRICS = ('hr10','ndcg10','mid_hr10','distinct_top1','coverage10','gini')
COMPARISONS = [('sft-balanced','sft-rqvae'),('raw','sft-balanced'),('raw','rule'),
               ('centered','raw'),('std','raw'),('std','centered')]
ROOT = Path('experiments/cf-exposure')
OUT = Path('docs/协同奖励曝光去偏_技术报告.md')
_WORKSPACE = None


def percentile_bin(freq):
    """Empirical percentile at the middle of each equal-frequency block, in [0,1)."""
    ordered = np.sort(freq)
    left = ordered.searchsorted(freq,side='left')
    right = ordered.searchsorted(freq,side='right')
    return ((left+right) * (2.5/len(freq))).astype(int).clip(0,4)


def load_panel(arm, seed, queries, nitems, expected_shards):
    folder = Path('work/cf-eval') / f'{arm}-{seed}'
    predictions = np.full((len(queries),10),-1,np.int32)
    base_identity = None
    for shard in range(expected_shards):
        dest = folder/f'shard-{shard:03d}'
        done = read(dest/'done.json')
        identity = read(dest/'identity.json')
        if (done['shard'],done['shards'],done['test_rows'],done['cc']) != (shard,expected_shards,len(queries),0):
            raise ValueError(f'Invalid receipt {dest}')
        if (identity['arm'],identity['seed'],identity['width'],identity['shards']) != (arm,seed,20,expected_shards):
            raise ValueError(f'Different protocol in {dest}')
        if base_identity and identity != base_identity:
            raise ValueError(f'Mixed checkpoint or input provenance at {dest}')
        base_identity = identity
        count = 0
        for path in sorted(dest.glob('block-*.json')):
            for row in read(path):
                i = row['request']
                if not 0 <= i < len(queries) or i % expected_shards != shard or predictions[i,0] >= 0:
                    raise ValueError(f'Overlapping or out-of-range request in {path}')
                if (row['user'],row['target']) != (queries[i]['user'],queries[i]['item']):
                    raise ValueError(f'Misaligned request {i}')
                ranked = row['ranking']
                if len(ranked)!=20 or len(set(ranked))!=20 or min(ranked)<0 or max(ranked)>=nitems:
                    raise ValueError('Invalid constrained Beam-20 list')
                predictions[i] = ranked[:10]
                count += 1
        if count != len(range(shard,len(queries),expected_shards)) or count != done['rows']:
            raise ValueError(f'Incomplete shard {dest}')
    if np.any(predictions < 0):
        raise ValueError(f'Missing requests for {arm}/{seed}')
    for filename in ('train.jsonl','test.jsonl','items.jsonl'):
        path = Path('work/data')/filename
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if base_identity['source'][str(path)] != digest:
            raise ValueError(f'Corpus changed since evaluation in {folder}')
    return predictions, base_identity


def gini(counts):
    """Include the zero-exposure catalogue items."""
    n = len(counts)
    ordered = np.sort(counts)
    return float((n+1-2*np.cumsum(ordered).sum()/ordered.sum())/n)


def mcnemar(a,b):
    # Exact two-sided conditional binomial test. Sum in log space for large discordance.
    a_only = int(np.count_nonzero(a & ~b))
    b_only = int(np.count_nonzero(b & ~a))
    total = a_only+b_only
    if total == 0:
        p = 1.
    else:
        k = min(a_only,b_only)
        log_p = math.lgamma(total+1)-math.lgamma(k+1)-math.lgamma(total-k+1)-total*math.log(2)
        term = cumulative = 1.
        for i in range(k,0,-1):
            term *= i/(total-i+1)
            cumulative += term
            if term <= 1e-16*cumulative:
                break
        p = min(1.,2*math.exp(log_p+math.log(cumulative)))
    return dict(a_only=a_only,b_only=b_only,p_two_sided=p)


class Predictions:
    def __init__(self, ranking, targets, buckets, nitems):
        self.ranking = ranking
        self.targets = targets
        self.buckets = buckets
        self.nitems = nitems
        matched = ranking == targets[:,None]
        self.hit = matched.any(1)
        self.ndcg = self.hit / np.log2(matched.argmax(1)+2)
        self.mid = (buckets >= 1) & (buckets < 4)

    def metrics(self, weight):
        n = weight.sum()
        exposure = np.bincount(self.ranking.ravel(), weights=np.repeat(weight,10), minlength=self.nitems)
        first = np.bincount(self.ranking[:,0], weights=weight, minlength=self.nitems)
        mid_n = weight[self.mid].sum()
        return np.array([(self.hit*weight).sum()/n, (self.ndcg*weight).sum()/n,
                         (self.hit[self.mid]*weight[self.mid]).sum()/mid_n if mid_n else np.nan,
                         (first>0).sum(),(exposure>0).mean(),gini(exposure)])


def user_counts(nusers, replicate):
    rng = np.random.default_rng(np.random.SeedSequence([20261209, int(replicate)]))
    return np.bincount(rng.integers(nusers,size=nusers), minlength=nusers)


def cached_array(path, build):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not path.exists():
            array = build()
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                np.save(f, array, allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, path)
    return np.load(path, mmap_mode='r', allow_pickle=False)


def draw_table(users, reps):
    _, inverse = np.unique(users, return_inverse=True)
    nusers = int(inverse.max()) + 1
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    path = Path('work/cf/bootstrap/draws') / f'{source}-{nusers}-{reps}.npy'
    def build():
        table = np.empty((reps,nusers), dtype=np.min_scalar_type(nusers))
        for r in range(reps):
            table[r] = user_counts(nusers,r)
        return table
    return cached_array(path, build)


def bootstrap_chunk(replicates):
    users, nusers, panels, draws = _WORKSPACE
    output = np.empty((len(replicates),len(panels),len(METRICS)))
    for idx,r in enumerate(replicates):
        counts = user_counts(nusers, r) if draws is None else draws[r]
        weights = counts[users]
        output[idx] = [panel.metrics(weights) for panel in panels]
    return output


def bootstrap(panels, users, nrep, workers, draws=None):
    global _WORKSPACE
    _, inverse = np.unique(users,return_inverse=True)
    _WORKSPACE = inverse,int(inverse.max()+1),panels,draws
    batches = [a for a in np.array_split(np.arange(nrep),workers*2) if len(a)]
    try:
        if workers == 1:
            output = [bootstrap_chunk(batch) for batch in batches]
        else:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
                output = list(pool.map(bootstrap_chunk,batches))
    finally:
        _WORKSPACE = None
    return np.concatenate(output)


def number(value):
    return float(value) if np.isfinite(value) else None


def estimates(point, samples):
    result = {}
    for i,name in enumerate(METRICS):
        valid = samples[np.isfinite(samples[:,i]),i]
        ci = np.quantile(valid,[.025,.975]).tolist() if valid.size else [None,None]
        result[name] = dict(value=number(point[i]),ci95=ci,n_valid=int(valid.size))
    return result


def report_inputs():
    queries = rows('work/data/test.jsonl')
    items = rows('work/data/items.jsonl')
    nitems = len(items)
    targets = np.array([r['item'] for r in queries],int)
    freq = np.bincount([r['item'] for r in rows('work/data/train.jsonl')],minlength=nitems)
    if len(freq)!=nitems or targets.min()<0 or targets.max()>=nitems:
        raise ValueError('Out-of-range train or test targets')
    buckets = percentile_bin(freq)[targets]
    return queries, nitems, targets, buckets


def panel_samples(key, panel, users, draws, workers):
    fingerprint = hashlib.sha256(Path(draws.filename).name.encode())
    for array in (panel.ranking,panel.targets,panel.buckets,np.unique(users,return_inverse=True)[1]):
        fingerprint.update(np.ascontiguousarray(array).tobytes())
    fingerprint.update(str(panel.nitems).encode())
    path = Path('work/cf/bootstrap/panels') / key / (fingerprint.hexdigest()+'.npy')
    return cached_array(path, lambda: bootstrap([panel],users,len(draws),workers,draws)[:,0])


def prepare_panel(arm,seed,shards,reps,workers):
    queries,nitems,targets,buckets = report_inputs()
    users = [q['user'] for q in queries]
    ranking,_ = load_panel(arm,seed,queries,nitems,shards)
    panel = Predictions(ranking,targets,buckets,nitems)
    panel_samples(f'{arm}-{seed}',panel,users,draw_table(users,reps),workers)


def summarize(shards, reps, workers):
    queries,nitems,targets,buckets = report_inputs()
    panels, input_hashes = [], {}
    for arm,seed in KEYS:
        ranking, identity = load_panel(arm,seed,queries,nitems,shards)
        panels.append(Predictions(ranking,targets,buckets,nitems))
        input_hashes[f'{arm}-{seed}'] = identity
    users = [q['user'] for q in queries]
    draws = draw_table(users,reps)
    samples = np.stack([panel_samples(f'{arm}-{seed}',panel,users,draws,workers)
                        for (arm,seed),panel in zip(KEYS,panels,strict=True)],axis=1)
    point = np.array([p.metrics(np.ones(len(queries),int)) for p in panels])
    counts = np.bincount(buckets,minlength=5)
    upstream = read('experiments/upstream-gate.json')
    if not upstream['passed']:
        raise ValueError('Upstream protocol gate failed')
    receipts = {f'{a}-{s}':read(Path('work/cf/runs')/f'{a}-{s}'/'trained.json') for a,s in KEYS}
    result = dict(upstream=upstream, data_protocol=read('experiments/data_summary.json'),
                  cf_protocol=read('experiments/cf/sasrec.json'), training=receipts, bootstrap=dict(unit='user',repetitions=reps,seed=20261209,ci='percentile 95%'),
                  requests=len(queries),users=len(set(users)),catalogue=nitems,width=20,
                  cc=0,popularity=dict(item_count='training next-item targets',percentile='midrank; ties kept',
                  test_requests=counts.tolist()),inputs=input_hashes,arms={},comparisons={})
    for arm in ARMS:
        indices = [i for i,(a,s) in enumerate(KEYS) if a==arm]
        values = point[indices]
        measurements = estimates(values.mean(0), samples[:,indices].mean(1))
        for i,name in enumerate(METRICS):
            measurements[name]['seed_sd'] = number(values[:,i].std(ddof=1)) if len(values)>1 else None
        entries = {}
        for i in indices:
            binned = np.bincount(buckets,weights=panels[i].hit,minlength=5)
            entries[str(KEYS[i][1])] = dict(metrics=estimates(point[i],samples[:,i]),
                    bucket_hr10=[number(b/c) if c else None for b,c in zip(binned,counts)])
        result['arms'][arm] = dict(seeds=entries,metrics=measurements)
    for a,b in COMPARISONS:
        diffs, draws, tests = [], [], {}
        for seed in ([42] if a.startswith('sft-') else SEEDS):
            i = KEYS.index((a,seed))
            j = KEYS.index((b,42 if b.startswith('sft-') else seed))
            d = point[i]-point[j]
            bs = samples[:,i]-samples[:,j]
            diffs.append(d)
            draws.append(bs)
            tests[str(seed)] = dict(metrics=estimates(d,bs),hit_mcnemar=mcnemar(panels[i].hit,panels[j].hit))
        result['comparisons'][f'{a} minus {b}'] = dict(seeds=tests,
                    metrics=estimates(np.mean(diffs,0),np.mean(draws,0)))
    return result


def format_value(v):
    return '—' if v is None else f'{v:.5g}'


def markdown(result):
    lines = ['# 协同奖励曝光去偏实验','','## 问题定义','',
             '冻结的协同模型对不同商品给出不同平均分。本实验测量逐商品去均值与标准化对推荐准确率和曝光分布的影响。',
             '','## 方法与数学形式','',
             r'以同一均衡码本 SFT 的冻结策略作为四种 GRPO 奖励的共同起点。原始奖励是 $f(u,i)$。中心化奖励是 $f(u,i)-m_i$。标准化奖励再除以 $\max(\sigma_i,s_0)$。均值与标准差来自训练历史，$s_0$ 取目录商品标准差的第十百分位数。',
             '','## 实验协议','',
             f"Industrial_and_Scientific 测试集含 {result['requests']:,} 次请求、{result['users']:,} 名用户和 {result['catalogue']:,} 件目录商品。约束束宽为 20，统计前 10 件商品。完整请求覆盖与非法计数 CC={result['cc']} 通过逐分片校验。",
             '每个模型输出相同请求上的排序。对测试用户整组有放回抽样，保留其所有请求。区间采用配对重采样的百分位数法。每次重采样重新计算独立商品数、覆盖率和含零曝光商品的基尼系数。种子间对比共用同一批用户权重。',
             f"重采样 {result['bootstrap']['repetitions']:,} 次。SFT 对照各运行 1 个种子，强化学习配置各运行 3 个种子（42、43、44）。单种子的双侧精确 McNemar 检验只比较同请求命中与否。", 
             '','## 主结果与统计检验','','| 方法 | 种子数 | HR@10 | NDCG@10 | 腰部 HR@10 | 独立 Top-1 | Coverage@10 | Gini |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        entry = result['arms'][arm]
        def cell(m):
            v = entry['metrics'][m]
            return format_value(v['value'])+((' ± '+format_value(v['seed_sd'])) if v['seed_sd'] is not None else '')
        lines.append('| '+' | '.join([arm,str(len(entry['seeds'])),*(cell(m) for m in METRICS)])+' |')
    lines += ['','表内给出种子均值与样本标准差。以下列出跨种子平均差值及用户配对 95% 区间。','',
              '| 比较 | ΔHR@10 | ΔNDCG@10 | Δ腰部 HR@10 | Δ独立 Top-1 | ΔCoverage@10 | ΔGini |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for pair,entry in result['comparisons'].items():
        cells = []
        for m in METRICS:
            v=entry['metrics'][m]
            lo,hi=v['ci95']
            cells.append(f"{format_value(v['value'])} [{format_value(lo)}, {format_value(hi)}]")
        lines.append('| '+' | '.join([pair,*cells])+' |')
    lines += ['','## 量化与流行度机理分析','',
              '商品频次取训练集中该商品作为下一件目标商品的次数。在全目录的频次中按并列中秩确定五分位桶，腰部合并第 2 至 4 桶。五个桶的测试请求数依次为 '+ '、'.join(map(str,result['popularity']['test_requests']))+'。',
              '', '![系统流程](../figures/cf-exposure/pipeline.svg)','',
              '![策略对比](../figures/cf-exposure/policies.svg)','',
              '![流行度分桶](../figures/cf-exposure/popularity.svg)','',
              '## 局限性','',
              '用户区间以已训练的检查点为条件。三种子标准差刻画本实验内的训练波动。覆盖率与独立 Top-1 对样本规模敏感，重采样区间反映测试用户构成变化。McNemar 以请求为单位，同一用户的多条请求可能相关。',
              'Raw 与 Centered 的学习率相同，Std 的学习率更高。Std 与 Raw 的差值同时受奖励和学习率影响。',
              '','[完整结果与逐种子检验](../experiments/cf-exposure/summary.json)']
    idx = lines.index('## 量化与流行度机理分析') + 2
    evidence = []
    for a,b in [('raw','sft-balanced'),('centered','raw'),('std','raw')]:
        paired = result['comparisons'][f'{a} minus {b}']['metrics']
        parts = []
        for key,name in [('distinct_top1','独立 Top-1'),('gini','Gini'),('mid_hr10','腰部 HR@10')]:
            estimate = paired[key]
            if estimate['value'] is None:
                parts.append(f'{name} 的目标切片为空')
                continue
            lo,hi = estimate['ci95']
            direction = '增加' if estimate['value']>0 else '减少' if estimate['value']<0 else '变化为'
            parts.append(f"{name}{direction} {format_value(abs(estimate['value']))}（95% 区间 [{format_value(lo)}, {format_value(hi)}]）")
        evidence.append(f"{a} 相对 {b}，"+'，'.join(parts)+'。')
    lines[idx:idx] = [*evidence,'']
    table = ['| 量化方法 | 三层活跃码数 | 独立两层前缀 | 最大碰撞桶 | 原生 MSE | 同口径全目录 MSE | 同口径训练窗外 MSE |',
             '|---|---|---:|---:|---:|---:|---:|']
    for arm, q in result['upstream']['arms'].items():
        codes = ' / '.join(map(str,q['active_codes']))
        shared = q['shared_reconstruction']
        table.append(f"| {arm} | {codes} | {q['unique_l12']} | {q['max_collision_bucket']} | {format_value(q.get('mse'))} | {format_value(shared['catalog_mse'])} | {format_value(shared['outside_train_mse'])} |")
    lines[idx:idx] = [*table,'','同口径 MSE 使用训练窗商品拟合三层码字的加法最小二乘解码器，对全目录和训练窗外商品分别评估。FLASH 的原生 MSE 留空。','','[四路量化统计与语义层级门禁](../experiments/upstream-gate.json)','']
    OUT.parent.mkdir(parents=True,exist_ok=True)
    tmp=OUT.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(OUT)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--replicates',type=int,default=2000)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-draws',action='store_true')
    modes.add_argument('--prepare-panel',nargs=2,metavar=('ARM','SEED'))
    parser.add_argument('--workers',type=int,default=min(8,len(os.sched_getaffinity(0))) if hasattr(os,'sched_getaffinity') else 1)
    args=parser.parse_args()
    if min(args.workers,args.shards,args.replicates)<=0:
        parser.error('counts must be positive')
    if args.prepare_draws:
        table=draw_table([q['user'] for q in rows('work/data/test.jsonl')],args.replicates)
        print('Prepared user counts:',table.shape,'bytes:',table.nbytes)
        raise SystemExit(0)
    if args.prepare_panel:
        arm,seed=args.prepare_panel
        os.nice(10)
        prepare_panel(arm,int(seed),args.shards,args.replicates,args.workers)
        raise SystemExit(0)
    summary=summarize(args.shards,args.replicates,args.workers)
    write(ROOT/'summary.json',summary)
    from .figures import render
    render(ROOT/'summary.json')
    markdown(summary)

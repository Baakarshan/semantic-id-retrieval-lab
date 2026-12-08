"""Aggregate the frozen test panel with paired user bootstrap and seed variation."""
from .ledger import publish
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .data import read,write,stage
from .evaluate import KS
from .train import SEEDS,directory

def records(arm,seed):
    root=directory(arm,seed,False)
    stats=read(root/"evaluation.json")
    if not stats["complete"]:raise ValueError("Evaluation unfinished")
    files=sorted((root/"requests").glob("*.json"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        arr=list(pool.map(read,files))
    return stats,np.asarray([[x["request"],x["user"],x["target"],x["rank"],x["beam_rank"]] for x in arr])

def measures(rank):
    return np.column_stack([*(rank<=k for k in KS),(rank<=10)/np.log2(rank+1)])

def interval(values,users):
    unique,ii=np.unique(users,return_inverse=True)
    count=np.bincount(ii); sums=np.column_stack([np.bincount(ii,weights=x) for x in values.T])
    rng=np.random.default_rng(42);boots=[]
    for _ in range(100):
        ids=rng.integers(len(unique),size=(20,len(unique)))
        boots.extend(sums[ids].sum(1)/count[ids].sum(1)[:,None])
    bounds=np.quantile(boots,[.025,.975],axis=0)
    return [dict(mean=float(c),lo=float(a),hi=float(b)) for c,a,b in zip(values.mean(0),*bounds)]

def main():
    docs=Path("docs");ex=Path("experiments");docs.mkdir(exist_ok=True);ex.mkdir(exist_ok=True)
    baseline,ref=records("sft",42);identity=ref[:,:3];u=ref[:,1]
    if not np.array_equal(ref[:,0],np.arange(len(ref))):raise ValueError("Unordered test records")
    names=[*(f"Hit@{k}" for k in KS),"NDCG@10"]
    alternative,alt=records("sft-nrl",42)
    if not np.array_equal(identity,alt[:,:3]):
        raise ValueError("SFT quantization comparison requires identical requests")
    values={"sft":[measures(ref[:,3])],"sft-nrl":[measures(alt[:,3])]}
    stats={"sft":[baseline],"sft-nrl":[alternative]};allr={}
    quant=read("experiments/quantization.json")["arms"]
    if baseline["training"]["starting_weights_sha256"]!=alternative["training"]["starting_weights_sha256"]:
        raise ValueError("Independent SFT runs used different base weights")
    if baseline["training"]["quantizer"]!="rqvae" or alternative["training"]["quantizer"]!="nrl":
        raise ValueError("SFT codebook identity mismatch")
    for name in ("grpo","anchor"):
        values[name]=[];stats[name]=[];allr[name]=[]
        for seed in SEEDS:
            st,arr=records(name,seed)
            if not np.array_equal(identity,arr[:,:3]):raise ValueError("Test request mismatch")
            if (st["training"]["starting_weights_sha256"]!=baseline["training"]["weights_sha256"]
                    or st["training"]["sid_sha256"]!=baseline["training"]["sid_sha256"]):
                raise ValueError("RL arm did not start from the frozen main SFT and SID")
            stats[name].append(st);values[name].append(measures(arr[:,3]));allr[name].append(arr[:,3])
    means={k:np.mean(v,axis=0) for k,v in values.items()}
    comparisons={}
    for key,base in (("sft-nrl","sft"),("grpo","sft"),("anchor","sft"),("anchor","grpo")):
        comparisons[f"{key}-{base}"]=dict(zip(names,interval(means[key]-means[base],u)))
    shifts={}
    for split,bounds in {"1":(1,1),"2–10":(2,10),"11–50":(11,50),"51–100":(51,100),"101–200":(101,200),"201–500":(201,500),"501+":(501,np.inf)}.items():
        mask=(ref[:,3]>=bounds[0])&(ref[:,3]<=bounds[1]);n=int(mask.sum())
        per={}
        for arm in allr:
            q=np.asarray(allr[arm])[:,mask]
            per[arm]=dict(worse_fraction=float((q>ref[mask,3]).mean()) if n else None,
                          hit500_change=np.mean((q<=500).astype(float)-(ref[mask,3]<=500),axis=1).tolist() if n else None)
        shifts[split]=dict(n=n,arms=per)
    result=dict(complete=True,n=len(u),catalogue=baseline["full_catalogue"],real_users=len(np.unique(u)),
                seeds=list(SEEDS),bootstrap_draws=2000,bootstrap_seed=42,
                estimates={k:dict(zip(names,interval(v,u))) for k,v in means.items()},comparisons=comparisons,
                seed_means={k:np.asarray(v).mean(1).tolist() for k,v in values.items()},metrics=names,
                rank_slices=shifts,runs=stats,quantizers=quant)
    publish()
    from scripts.plot_recall import plots
    plots(result)
    report=["# 语义离散化与强化学习召回保真","",
        "## 1. 问题背景与定义","","研究同一语义物品树上的精确全目录排序。目标为每条真实未来请求的下一次交互。","","## 2. 方法原理与关键模块","",
        "多任务监督微调训练序列到 SID、商品文本与 SID 双向映射、历史到商品标题。GRPO 从受限 Beam-16 获取合法候选。本项目复核既有的候选集外前缀锚定，在近邻集计算冻结 SFT 到策略的前向 KL。原论文式 (1) 累计三层码，本项目的全目录评分还包含 EOS 与条件性碰撞序号。[原论文第 5.1 节](https://arxiv.org/abs/2611.22838)","",
        "![系统与损失](figures/recall-pipeline.png)","","## 3. 实验设置与基线协议","",
        f"固定 Industrial 数据的全局时间 8∶1∶1 划分。最大历史长度 10。测试含 {result['n']} 条请求、{result['real_users']} 名用户及 {result['catalogue']} 个候选。两组 RL 各使用 42、2024、2025 三个种子。训练使用 FP32 参数与 BF16 自动混合精度。","","## 4. 定量结果与统计检验","",
        "| 策略 | "+" | ".join(names)+" |","|---|"+"---:|"*len(names)]
    labels={"sft":"RQ-VAE SFT","sft-nrl":"NRL SFT","grpo":"RQ-VAE GRPO","anchor":"RQ-VAE GRPO + Anchor"}
    for name in means:
        cells=[]
        for col in names:
            est=result["estimates"][name][col];x=f"{est['mean']:.5f} [{est['lo']:.5f}, {est['hi']:.5f}]"
            levels=sorted({result["estimates"][k][col]["mean"] for k in means},reverse=True)
            if est["mean"]==levels[0]:x="**"+x+"**"
            elif len(levels)>1 and est["mean"]==levels[1]:x="<u>"+x+"</u>"
            cells.append(x)
        report.append("| "+labels[name]+" | "+" | ".join(cells)+" |")
    report+=["","### 码本与检查点谱系","","Qwen2.5-0.5B Base 在两组 SFT 中独立学习。六组 RL 共享 RQ-VAE SFT 权重和同一目录。SFT 的完整训练窗最多训练 4 轮，整段上下文上限为 256。RL 使用训练窗最近至多 20,000 条请求，训练 1 轮。","",
        "| 训练组 | 种子 | 量化器 | 训练请求或多任务样本 | 起始权重 SHA-256 前缀 | 最终权重 SHA-256 前缀 | SID SHA-256 前缀 |",
        "|---|---:|---|---:|---|---|---|"]
    for arm,records_for_arm in stats.items():
        for record in records_for_arm:
            t=record["training"]
            report.append(f"| {labels[arm]} | {t['seed']} | {t['quantizer']} | {t['train_examples']} | {t['starting_weights_sha256'][:16]} | {t['weights_sha256'][:16]} | {t['sid_sha256'][:16]} |")
    report+=["","| 量化器 | 重建 MSE | 三元组超额碰撞占比 | 最终映射碰撞率 | 各层码本利用率 |","|---|---:|---:|---:|---|"]
    for arm in ("rqvae","nrl","balanced"):
        q=quant[arm]
        utilization=" / ".join(f"{v:.4f}" for v in q["codebook_utilization"])
        report.append(f"| {arm} | {q['mse']:.6f} | {q['fraction_excess_triples']:.5f} | {q['final_collision_rate']:.5f} | {utilization} |")
    report+=["","表中区间为固定种子平均后的 2,000 次用户成组配对 Bootstrap 区间。逐种子指标、Beam-50 辅助结果和非法数列于实验台账。","",
        "![召回深度变化](figures/recall-delta.png)","","## 5. 消融实验与机理诊断","",
        "按冻结 SFT 的真值名次分组。下图给出各臂相对 SFT 的 Hit@500 变化。","",
        "![名次迁移](figures/rank-migration.png)","","## 6. 结论与局限性",""]
    for comp in comparisons:
        for metric in ("Hit@10","Hit@500","NDCG@10"):
            v=comparisons[comp][metric]
            report.append(f"- {comp} 的 {metric} 绝对差为 {v['mean']:+.5f}，95% 区间 [{v['lo']:+.5f}, {v['hi']:+.5f}]。")
    report+=["","结论覆盖本次固定语义码本、Industrial 域与三个训练种子。受限束搜索构成确定性 rollout 策略。较窄子树的近邻数按实际可用数量计入。",""]
    (docs/"training-report.md").write_text("\n".join(report))
    write(ex/"summary.json",result)
    stage("complete",1,1)

if __name__=="__main__":main()

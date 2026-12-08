"""Publish the quantizer audit directly from verified aggregate JSON."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    result = json.loads(Path('experiments/quantization.json').read_text())
    panel = json.loads(Path('experiments/data_summary.json').read_text())
    arms = result['arms']
    ids = list(arms)
    labels = ['RQ-VAE', 'RQ-VAE + NRL', 'Constrained RQ-KMeans']
    rates = [arms[a]['fraction_excess_triples']*100 for a in ids]
    used = np.array([arms[a]['codebook_utilization'] for a in ids])*100
    plt.rcParams.update({'font.family':['DejaVu Sans','sans-serif'], 'axes.spines.top':False, 'font.size':9})
    fig, left = plt.subplots(figsize=(5.5,4))
    right = left.twinx()
    right.spines['top'].set_visible(False)
    xs = np.arange(len(ids))
    left.bar(xs, rates, width=.42, color='#5694b0', label='Three-code collisions')
    for layer, style, mark, color in zip(range(3), ['-','--',':'], ['o','s','^'], ['#cc7952','#287d6a','#86619b']):
        right.plot(xs, used[:,layer], label=f'Codebook {layer+1}', marker=mark, linestyle=style, color=color)
    left.set_xticks(xs, labels, rotation=12, ha='right')
    left.set_ylabel('Excess items per catalogue (%)')
    right.set_ylabel('Codebook utilization (%)')
    right.set_ylim(0,105)
    left.set_ylim(bottom=0)
    left.grid(axis='y', linestyle='--', alpha=.25)
    h1,l1=left.get_legend_handles_labels()
    h2,l2=right.get_legend_handles_labels()
    fig.legend(h1+h2,l1+l2,loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.86))
    directory=Path('docs/figures');directory.mkdir(exist_ok=True,parents=True)
    for suffix in ('png','pdf'):
        fig.savefig(directory/f'quantization.{suffix}',dpi=350)
    plt.close(fig)
    summary = ['# 商品语义量化阶段报告', '', '## 1. 问题背景与形式化定义', '',
        '用三层离散码表示商品文本。碰撞率定义为多余三元组数除以商品数。', '',
        '## 2. 方法原理与关键模块', '',
        '固定 Qwen3-Embedding-4B 的最后词元向量。比较标准残差量化、相邻残差归一化损失与容量约束残差聚类。', '',
        '## 3. 实验设置与基线协议', '',
        f"种子为 42。历史长度上限为 10。全局时间按 8∶1∶1 切分，实际请求数为 {panel['records']}。"
        f" 训练窗可见商品为 {panel['train_catalog']} 个，全目录为 {panel['items']} 个。神经量化器精度为 FP32。", '',
        '## 4. 定量结果与统计检验', '',
        '| 方法 | 重建 MSE ↓ | 原始碰撞率 ↓ | 追加序号物品占比 ↓ | 最终碰撞率 ↓ |',
        '|---|---:|---:|---:|---:|']
    columns = ['mse','fraction_excess_triples','fraction_needing_ordinal','final_collision_rate']
    for name, label in zip(ids, labels):
        cells=[]
        for col in columns:
            val=arms[name][col]
            unique=sorted(set(arms[a][col] for a in ids))
            s=f'{val:.7f}'
            cells.append(f'**{s}**' if val==unique[0] else f'<u>{s}</u>' if len(unique)>1 and val==unique[1] else s)
        summary.append('| '+' | '.join([label,*cells])+' |')
    summary.extend(['', '表内为固定种子的确定性全目录指标。', '',
        '## 5. 消融实验与机理诊断', '', '![三层码的碰撞率与各层利用率](figures/quantization.png)', '',
        '## 6. 结论与局限性', '', '标准 RQ-VAE 码本用于主线 SFT 与两种 RL 训练。独立的 NRL 码本用于第二组 SFT。确定性第四位序号可区分共享三元组的商品。单种子量化结果未估计跨种子的变异。', '',
        '[原始汇总](../experiments/quantization.json)'])
    p=Path('docs/量化阶段报告.md')
    p.with_suffix('.tmp').write_text('\n'.join(summary)+'\n')
    p.with_suffix('.tmp').replace(p)


if __name__ == '__main__':
    main()

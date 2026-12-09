"""Render printable CF exposure figures from the final aggregate JSON."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from recstudy.data import read

POLICIES = ('rule','raw','centered','std')
COLORS = ('#676767','#D55E00','#0072B2','#009E73')
NAMES = ('Rule','Raw CF','Centered CF','Std CF')


def render(source):
    data = read(source)
    out = Path('figures/cf-exposure')
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Noto Sans CJK SC','SimHei'],
                         'font.size':8, 'svg.fonttype':'none', 'svg.hashsalt':'cf-exposure-20261209', 'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})

    def save(fig, name):
        for ext in ('png','pdf','svg'):
            metadata = {'Date':None} if ext=='svg' else {'CreationDate':None,'ModDate':None} if ext=='pdf' else {}
            fig.savefig(out/f'{name}.{ext}',dpi=400,bbox_inches='tight',metadata=metadata)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0,2.3),layout='constrained')
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    nodes = [(0.11,.70,'Catalogue text\nQwen3 embeddings'),(.36,.70,'Four quantizers\nreversible SID'),
             (.62,.70,'Multi-task SFT\nfrozen reference'),(.89,.70,'GRPO\nBeam-16 rollouts'),
             (.20,.17,'Training histories\nfrozen SASRec'),(.61,.17,'4,000 histories\nitem-wise mean and SD')]
    for i,(x,y,s) in enumerate(nodes):
        ax.text(x,y,s,ha='center',va='center',
                bbox=dict(boxstyle='round,pad=.48',fc='#f6f8fa',ec=COLORS[2 if i<4 else 3],lw=.9))
    for (x,y),(xx,yy) in [((.221,.70),(.26,.70)),((.465,.70),(.505,.70)),((.735,.70),(.785,.70)),
                             ((.32,.17),(.48,.17)),((.755,.20),(.87,.54))]:
        ax.annotate('',xy=(xx,yy),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='#394451',lw=1))
    save(fig,'pipeline')

    fields = [('hr10','HR@10'),('ndcg10','NDCG@10'),('distinct_top1','Distinct Top-1'),
              ('coverage10','Coverage@10'),('gini','Gini')]
    fig, axes = plt.subplots(1,5,figsize=(7.2,2.4),layout='constrained')
    for ax,(field,label) in zip(axes,fields):
        ax.set_title(label, fontsize=9)
        for i,(arm,color) in enumerate(zip(POLICIES,COLORS)):
            metric = data['arms'][arm]['metrics'][field]
            ax.bar(i,metric['value'],yerr=metric['seed_sd'],color=color,capsize=2,width=.72,
                   label=NAMES[i],error_kw={'lw':.8})
        ax.set_xticks([])
        ax.grid(axis='y',linestyle='--',alpha=.22)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=4,frameon=False)
    save(fig,'policies')

    fig, ax = plt.subplots(figsize=(5.9,3.1),layout='constrained')
    centers = np.arange(5)
    for i,(arm,color,name) in enumerate(zip(POLICIES,COLORS,NAMES)):
        seeds = data['arms'][arm]['seeds']
        values = np.asarray([r['bucket_hr10'] for r in seeds.values()],dtype=float)
        valid = np.isfinite(values).all(0)
        ax.bar(centers[valid]+(i-1.5)*.19,values[:,valid].mean(0),width=.18,
               yerr=values[:,valid].std(0,ddof=1),label=name,color=color,capsize=2,error_kw={'lw':.8})
    ax.set_xticks(centers,['0–20','20–40','40–60','60–80','80–100'])
    ax.set(xlabel='Training item frequency percentile',ylabel='HR@10')
    ax.set_axisbelow(True)
    ax.grid(axis='y',linestyle='--',alpha=.22)
    ax.legend(ncols=2,frameon=False)
    save(fig,'popularity')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('summary',type=Path,nargs='?',default=Path('experiments/cf-exposure/summary.json'))
    render(cli.parse_args().summary)

"""Render the trained models' aggregate metrics only."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plots(data):
    path=Path("docs/figures");path.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    def save(fig,name):
        fig.tight_layout()
        for ext in ("png","svg"):fig.savefig(path/(name+"."+ext),dpi=350,bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.5,3.8));ax.axis("off")
    boxes=[(.1,.6,"Item text\nQwen3 4B"),(.33,.6,"RQ-VAE / NRL\n3-level SID + ordinal"),
           (.56,.6,"Multi-task SFT\nfrozen reference"),(.84,.6,"Constrained GRPO\nBeam-16 + anchor KL")]
    for x,y,s in boxes:ax.text(x,y,s,ha="center",va="center",bbox=dict(boxstyle="round",facecolor="#deebf7",edgecolor="#0072b2"))
    for left,right in zip(boxes,boxes[1:]):ax.annotate("",xy=(right[0]-.086,.6),xytext=(left[0]+.09,.6),arrowprops=dict(arrowstyle="->"))
    ax.text(.7,.22,"Off-rollout same-prefix neighbors: KL(reference || policy)",ha="center")
    save(fig,"recall-pipeline")
    k=[3,5,10,50,100,200,500];base=np.array(data["seed_means"]["sft"])[0,:len(k)]
    fig,ax=plt.subplots(figsize=(5.5,4))
    for arm,color,ls,marker in (("grpo","#0072b2","-","o"),("anchor","#d55e00","--","s")):
        y=100*(np.array(data["seed_means"][arm])[:,:len(k)]-base)
        m=y.mean(0);sd=y.std(0,ddof=1);ax.plot(k,m,label=arm,color=color,linestyle=ls,marker=marker);ax.fill_between(k,m-sd,m+sd,color=color,alpha=.15)
    ax.set_xscale("log");ax.set_xticks(k,labels=k);ax.axhline(0,color="grey",lw=.7);ax.set(xlabel="Cutoff K",ylabel="Hit@K change vs SFT (pp)")
    ax.grid(axis="y",linestyle="--",alpha=.25);ax.legend();save(fig,"recall-delta")
    labels=list(data["rank_slices"]);x=np.arange(len(labels));fig,ax=plt.subplots(figsize=(5.5,4))
    for idx,(arm,color) in enumerate((("grpo","#0072b2"),("anchor","#d55e00"))):
        vals=[data["rank_slices"][label]["arms"][arm]["hit500_change"] for label in labels]
        valid=[j for j,v in enumerate(vals) if v is not None]
        if valid:
            arr=100*np.array([vals[j] for j in valid]);ax.bar(x[valid]+(idx-.5)*.38,arr.mean(1),.38,yerr=arr.std(1,ddof=1),label=arm,color=color,hatch="" if not idx else "//")
    ax.set_xticks(x,labels,rotation=30);ax.set(xlabel="Ground-truth rank under SFT",ylabel="Hit@500 change (pp)");ax.legend();ax.grid(axis="y",linestyle="--",alpha=.25);save(fig,"rank-migration")
if __name__=="__main__":
    import json
    plots(json.loads(Path("experiments/summary.json").read_text()))

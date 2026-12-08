"""Constrained generation and exhaustive likelihoods, with the full vocabulary partition."""
import copy
from collections import defaultdict
import numpy as np
import torch

class Trie:
    def __init__(self,paths,eos):
        self.edges=[{}]
        self.item={}
        self.terminals=[]
        self.eos=eos
        self.neighbors=[defaultdict(list),defaultdict(list)]
        self.paths=paths
        for i,path in enumerate(paths):
            for length in (1,2):self.neighbors[length-1][tuple(path[:length])].append(i)
            node=0
            for t in [*path,eos]:
                if t not in self.edges[node]:
                    self.edges[node][t]=len(self.edges)
                    self.edges.append({})
                node=self.edges[node][t]
            if node in self.item:raise ValueError("Duplicate SID")
            self.item[node]=i
            self.terminals.append(node)
        self.max_depth=max(map(len,paths))+1

    def anchors(self,pool,rng):
        used=set(pool)
        selected=[]
        counts=[]
        for n in (2,1):
            siblings=set()
            for i in pool:siblings.update(self.neighbors[n-1][tuple(self.paths[i][:n])])
            if n==1:
                two={tuple(self.paths[i][:2]) for i in pool}
                siblings={i for i in siblings if tuple(self.paths[i][:2]) not in two}
            options=sorted(siblings-used)
            take=min(8,len(options))
            chosen=list(map(int,rng.choice(options,take,replace=False))) if take else []
            counts.append(take)
            selected.extend(chosen)
            used.update(chosen)
        return selected,counts

def clone_cache(cache):
    # DynamicLayer.reorder_cache replaces K/V with index_select before appending.
    from transformers.cache_utils import DynamicCache,DynamicLayer
    if type(cache) is DynamicCache and not getattr(cache,"offloading",False) and all(type(x) is DynamicLayer for x in cache.layers):
        other=copy.copy(cache)
        other.layers=[copy.copy(layer) for layer in cache.layers]
        return other
    return copy.deepcopy(cache)

def advance(lm,cache,parents,tokens):
    c=clone_cache(cache)
    c.reorder_cache(parents)
    result=lm(input_ids=tokens[:,None],past_key_values=c,use_cache=True,logits_to_keep=1)
    return result.logits[:,-1].float().log_softmax(-1),result.past_key_values

@torch.inference_mode()
def tree_scores(lm,trie,prompt,width=None,chunk=64):
    """Keep the complete frontier for exact ranking; the beam route prunes every step."""
    device=lm.device
    def tensor(values):return torch.tensor(values,device=device,dtype=torch.long)
    result=lm(input_ids=tensor([prompt]),use_cache=True,logits_to_keep=1)
    root_lp=result.logits[:,-1].float().log_softmax(-1)
    output=np.full(len(trie.terminals),-np.inf)
    if width is None:
        def expand(nodes,lp,cache,scores):
            edges=[(j,tok,child) for j,n in enumerate(nodes) for tok,child in trie.edges[n].items()]
            if not edges:return
            parents,tokens,children=zip(*edges)
            p=tensor(parents); t=tensor(tokens)
            total=scores[p]+lp[p,t]
            leaves=[i for i,c in enumerate(children) if c in trie.item]
            if leaves:
                output[[trie.item[children[i]] for i in leaves]]=total[tensor(leaves)].cpu().numpy()
            remaining=[i for i,c in enumerate(children) if c not in trie.item]
            for s in range(0,len(remaining),chunk):
                sub=remaining[s:s+chunk]
                idx=tensor(sub)
                lp2,c2=advance(lm,cache,p[idx],t[idx])
                expand([children[i] for i in sub],lp2,c2,total[idx])
        expand([0],root_lp,result.past_key_values,root_lp.new_zeros(1))
        if not np.isfinite(output).all():raise ValueError("Incomplete exact catalogue")
        return output
    # Finished items compete against live prefixes without emitting extra tokens.
    nodes=[0]; scores=root_lp.new_zeros(1); cache=result.past_key_values; lp=root_lp
    finished={}
    for _ in range(trie.max_depth):
        edges=[(j,t,c) for j,n in enumerate(nodes) for t,c in trie.edges[n].items()]
        if not edges:break
        par,tok,children=zip(*edges)
        par=tensor(par);tok=tensor(tok)
        total=scores[par]+lp[par,tok]
        old=list(finished)
        combined=torch.cat((total,total.new_tensor([finished[k] for k in old])))
        idx=combined.argsort(descending=True,stable=True)[:width].tolist()
        keep=[]
        next_finished={}
        for i in idx:
            if i>=len(edges):
                leaf=old[i-len(edges)]; next_finished[leaf]=finished[leaf]
            elif children[i] in trie.item: next_finished[children[i]]=float(total[i])
            else:keep.append(i)
        finished=next_finished
        if not keep:break
        k=tensor(keep)
        scores=total[k]
        lp,cache=advance(lm,cache,par[k],tok[k])
        nodes=[children[i] for i in keep]
    for n,score in finished.items():output[trie.item[n]]=score
    ranking=np.argsort(-output,kind="stable")
    ranking=ranking[np.isfinite(output[ranking])]
    if len(ranking)!=min(width,len(output)):raise RuntimeError("Incomplete beam")
    return ranking

def rewards(pool,target):
    result=np.zeros(len(pool),np.float32)
    if target in pool:
        penalty=1/np.log2(np.arange(len(pool))+2)
        result[:]=-penalty/penalty.sum()
        result[list(pool).index(target)]=1.
    return result

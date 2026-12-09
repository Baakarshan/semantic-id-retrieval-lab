"""Regression checks for padded beam equivalence and resampling nonlinear exposure metrics."""
import math
import numpy as np
import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from cfstudy.evaluation import BatchedBeam
from cfstudy.report import Predictions, bootstrap, gini, mcnemar, percentile_bin
from recstudy.search import Trie,tree_scores


@pytest.mark.parametrize('width',[16,20])
@pytest.mark.parametrize('mixed_depth',[False,True])
def test_padded_beam_matches_independent_reference(width,mixed_depth):
    torch.manual_seed(11)
    config=Qwen2Config(vocab_size=72,hidden_size=32,intermediate_size=48,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,pad_token_id=0,eos_token_id=1)
    lm=Qwen2ForCausalLM(config).eval()
    paths=[[12+i,46+j,49,50] for i in range(24) for j in range(2)]
    if mixed_depth:
        paths=[path[:-1] if i % 3 else path for i,path in enumerate(paths)]
    trie=Trie(paths,1)
    prompts=[[3,4,5],[7,8,9,4,5],[5],[3,4,5]]
    expected=[tree_scores(lm,trie,p,width=width).tolist() for p in prompts]
    assert BatchedBeam(trie,lm.device,0,width)(lm,prompts)==expected


def test_metrics_with_repeated_users_and_unexposed_catalogue():
    pred=np.array([list(range(10)),list(range(2,12)),list(range(2,12))])
    panel=Predictions(pred,np.array([0,4,1]),np.array([0,2,3]),20)
    scores=panel.metrics(np.ones(3))
    assert np.isclose(scores[0],2/3) and np.isclose(scores[1],(1+.5)/3)
    assert tuple(scores[2:5])==(.5,2,.6)
    assert gini(np.array([0,0,4,0]))==.75
    assert gini(np.ones(6))==0
    # Repeating an entire user's requests preserves the set of distinct items.
    assert np.isclose(panel.metrics(np.array([2,0,2]))[3],2)
    one=bootstrap([panel,panel],[3,3,7],16,1)
    assert np.allclose(one[:,0],one[:,1],equal_nan=True)
    assert (percentile_bin(np.array([0,0,0,1,4]))==[1,1,1,3,4]).all()
    a=np.array([1,1,1,1,1,1,0],bool)
    b=np.zeros(7,bool)
    assert math.isclose(mcnemar(a,b)['p_two_sided'],2/64)


def test_full_report_from_disjoint_blocks(tmp_path,monkeypatch):
    from pathlib import Path
    import hashlib
    import json
    from cfstudy.report import KEYS, markdown, summarize
    from cfstudy.figures import render

    monkeypatch.chdir(tmp_path)
    def js(path,value):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))
    def jsonl(name,records):
        p=Path('work/data')/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(''.join(json.dumps(r)+'\n' for r in records))
        return str(p),hashlib.sha256(p.read_bytes()).hexdigest()
    queries=[dict(user=i//2,item=i*3) for i in range(7)]
    ids=dict([jsonl('test.jsonl',queries),jsonl('train.jsonl',[dict(item=i%9) for i in range(25)]),
              jsonl('items.jsonl',[dict(item=i) for i in range(22)])])
    for arm,seed in KEYS:
        js(f'work/cf/runs/{arm}-{seed}/trained.json',{})
        for shard in range(2):
            batch=[dict(request=i,user=q['user'],target=q['item'],ranking=list(range(20)))
                   for i,q in enumerate(queries) if i%2==shard]
            dest=Path('work/cf-eval')/f'{arm}-{seed}'/f'shard-{shard:03d}'
            js(dest/'block-0000000.json',batch)
            js(dest/'done.json',dict(rows=len(batch),test_rows=len(queries),shard=shard,shards=2,cc=0))
            js(dest/'identity.json',dict(arm=arm,seed=seed,width=20,shards=2,source=ids))
    js('experiments/upstream-gate.json',dict(passed=True,arms={}))
    js('experiments/data_summary.json',{})
    js('experiments/cf/sasrec.json',{})
    result=summarize(2,20,1)
    assert result['requests']==len(queries)
    assert result['comparisons']['std minus raw']['metrics']['coverage10']['ci95']==[0.,0.]
    js('experiments/cf-exposure/summary.json',result)
    render('experiments/cf-exposure/summary.json')
    markdown(result)
    assert len(list(Path('figures/cf-exposure').glob('*')))==9
    assert Path('docs/协同奖励曝光去偏_技术报告.md').stat().st_size>1000


def test_cached_panel_replicates_equal_joint_draws(tmp_path,monkeypatch):
    from cfstudy.report import draw_table, panel_samples
    monkeypatch.chdir(tmp_path)
    users=[3,3,7]
    ranked=np.array([list(range(10)),list(range(2,12)),list(range(2,12))])
    panels=[Predictions(r,np.array([0,4,1]),np.array([0,2,3]),20)
            for r in (ranked,ranked[:,::-1])]
    reference=bootstrap(panels,users,32,1)
    draws=draw_table(users,32)
    separate=[panel_samples('same-key',p,users,draws,2) for p in panels]
    np.testing.assert_array_equal(reference,np.stack(separate,axis=1))
    np.testing.assert_array_equal(panel_samples('same-key',panels[0],users,draws,1),reference[:,0])

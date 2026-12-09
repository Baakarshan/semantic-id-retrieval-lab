import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cfstudy.collaborative import SASRec, FrozenRewards, calibrate, tensors
from cfstudy.protocol import QueryCorpus, data_key
from cfstudy.train import batch_indices


def test_frozen_rewards_and_padding(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(42)
    rows = [{"history":[1],"item":3},{"history":[2,1,3],"item":4},{"history":[0,3],"item":1}]
    histories, labels = tensors(rows,5,torch.device("cpu"))
    model = SASRec(5,width=8).eval()
    with torch.no_grad():
        vectors = model(histories)
        assert torch.all(vectors.isfinite())
        assert torch.allclose(vectors[0],model(histories[:1])[0],atol=1e-6)
        weights = model.item.weight.detach()[1:]
        logits = vectors @ weights.T
        mean,std,s0=calibrate(vectors,weights,torch.arange(3))
        assert torch.allclose(mean,logits.mean(0),atol=1e-6)
        assert torch.allclose(std,logits.std(0,unbiased=False),atol=1e-6)
        assert np.isclose(s0,np.quantile(std,0.1))
        folder=Path("work/cf")
        folder.mkdir(parents=True)
        torch.save(dict(request=vectors,item=weights,mean=mean,std=std,s0=s0),folder/"statistics.pt")
        frozen=FrozenRewards("cpu")
        assert torch.allclose(frozen.score("raw",2,[4,1,2]),logits[2,[4,1,2]])
        assert torch.allclose(frozen.score("centered",2,[4,1,2]),(logits-mean)[2,[4,1,2]])
        assert torch.allclose(frozen.score("std",2,[4,1,2]),((logits-mean)/std.clamp_min(s0))[2,[4,1,2]],atol=2e-6)
    with pytest.raises(ValueError): tensors([{"history":[],"item":0}],5,"cpu")


def test_actual_rng_coverage_and_fixed_source(tmp_path,monkeypatch):
    a=[batch_indices(42,i,11,4,True) for i in range(3)]
    b=[batch_indices(43,i,11,4,True) for i in range(3)]
    assert sorted(np.concatenate(a))==list(range(11))
    assert np.any(np.concatenate(a)!=np.concatenate(b))
    monkeypatch.chdir(tmp_path)
    p=Path("work/data")
    p.mkdir(parents=True)
    (p/"complete.json").write_text('{"time_unit":"unix_milliseconds"}')
    with pytest.raises(ValueError): data_key()
    digests={}
    for name in ("items","train","valid"):
        file=p/(name+".jsonl")
        file.write_text(name)
        digests[file.name]=hashlib.sha256(name.encode()).hexdigest()
    (p/"complete.json").write_text(json.dumps(dict(min_user=5,min_item=5,history_max=10,hash=digests)))
    assert data_key()==digests
    (p/"train.jsonl").write_text("changed")
    with pytest.raises(ValueError): data_key()


class CountingTokenizer:
    class backend_tokenizer:
        @staticmethod
        def to_str(): return "toy"
    def __call__(self,texts,add_special_tokens=False):
        return {"input_ids":[list(range(len(t.split()))) for t in texts]}


def test_fusion_has_history_titles_and_targets_survive_512(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    c=object.__new__(QueryCorpus)
    c.tok=CountingTokenizer()
    c.quantizer="balanced"
    c.paths=[[4,5,6,7],[4,5,6,8]]
    c.names=["<a><b><c><d0>","<a><b><c><d1>"]
    c.items=[{"title":"long "*740},{"title":"second title"}]
    c.queries={"train":[{"item":1,"history":[0]}]}
    assert "long" in c.instruction(c.queries["train"][0],True)
    p=Path("work/data")
    p.mkdir(parents=True)
    digests={}
    for name in ("items","train","valid"):
        item=p/(name+".jsonl");item.write_text(name)
        digests[item.name]=hashlib.sha256(name.encode()).hexdigest()
    (p/"complete.json").write_text(json.dumps(dict(min_user=5,min_item=5,history_max=10,hash=digests)))
    sid=Path("work/quant/full/balanced/sid.json")
    sid.parent.mkdir(parents=True)
    sid.write_text("[]")
    pairs,gate=c.sft_pairs()
    assert gate["examples"]==6 and gate["prompts_left_truncated"]>0
    assert gate["prompt_p99_untruncated"]>512 and gate["truncated_target_sids"]==0
    assert all(len(p)+len(t)+1<=512 for p,t in pairs)
    assert pairs[0][1]==pairs[len(pairs)-1][1]==c.paths[1]

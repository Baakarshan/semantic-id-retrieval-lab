import numpy as np
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from recstudy.search import tree_scores,Trie,rewards
from recstudy.train import Policy

def test_exact_includes_variable_length_eos_and_prompt_scores():
    torch.manual_seed(17)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=64,hidden_size=32,num_attention_heads=4,
        num_key_value_heads=2,num_hidden_layers=1,intermediate_size=64)).eval()
    paths=[[8,10,12],[8,10,12,23],[11,12,14],[11,12,15],[11,13,14]]
    prompt=[4,2,9,15];tree=Trie(paths,1)
    scores=tree_scores(model,tree,prompt,chunk=2)
    tokens,lengths=Policy(model,1)([(prompt,s) for s in paths])
    expected=np.array([float(x.detach().sum()) for x in tokens.split(lengths)])
    np.testing.assert_allclose(scores,expected,rtol=2e-6)
    np.testing.assert_array_equal(tree_scores(model,tree,prompt,width=16),(-expected).argsort())

def test_anchor_exclusions_and_ranked_reward():
    paths=[[1,j,k] for j in range(5) for k in range(20)]
    tree=Trie(paths,999)
    selected,counts=tree.anchors([0,1],np.random.default_rng(42))
    assert counts==[8,8] and len(set(selected))==16 and not {0,1}.intersection(selected)
    assert all(paths[i][:2]==[1,0] for i in selected[:8])
    assert all(paths[i][0]==1 and paths[i][1]!=0 for i in selected[8:])
    pos=rewards([89,72,53],72)
    assert pos[1]==1 and pos[0]<pos[2]<0
    assert np.all(rewards([89,72,53],11)==0)

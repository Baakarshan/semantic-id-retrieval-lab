"""New SFT and GRPO trials. Launch under torchrun, including single-GPU trials."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM

from cfstudy.collaborative import FrozenRewards
from cfstudy.protocol import (BASE, LRS, RL, ROOT, SEEDS, SFT, QueryCorpus, codebook,
                              data_key, digest, prepare_tokenizer, run_dir, sid_path)
from recstudy.data import read, write
from recstudy.search import Trie, rewards, tree_scores
from recstudy.train import Policy, export, weight_digest


def load_model(source, tokenizer, train):
    lm = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, local_files_only=True,
                                              attn_implementation="sdpa")
    if lm.config.hidden_size != 896 or lm.config.num_hidden_layers != 24:
        raise ValueError("Expected the Qwen2.5-0.5B architecture")
    if len(tokenizer) > lm.get_input_embeddings().num_embeddings:
        lm.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    if train:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    else:
        lm.eval().requires_grad_(False)
    return lm.cuda()


def batch_indices(seed, step, count, batch, sft):
    steps = math.ceil(count / batch)
    epoch, position = divmod(step, steps)
    # Cache the permutation outside training's inner loop.
    ids = permutation(seed + epoch, count)[position * batch:(position + 1) * batch]
    if not sft and len(ids) < batch:
        ids = np.r_[ids, permutation(seed + epoch + 1, count)[:batch - len(ids)]]
    return ids


from functools import lru_cache
@lru_cache(maxsize=2)
def permutation(seed, count):
    return np.random.default_rng(seed).permutation(count)


def rollout_runner(lm, corpus, trie, maximum, path, rank):
    """Choose the fastest rank-identical decode on real validation prompts."""
    from cfstudy.evaluation import BatchedBeam
    prompts = [corpus.prompt(r) for r in corpus.queries["valid"][:min(8, maximum * 2)]]
    beam = BatchedBeam(trie, lm.device, corpus.tok.eos_token_id, width=16)
    def decode(items, size):
        if size == 0:
            return [tree_scores(lm,trie,p,width=16).tolist() for p in items]
        return [result for i in range(0,len(items),size) for result in beam(lm,items[i:i+size])]
    trials = []
    reference = None
    lm.eval()
    for size in (0,1,2,4,8):
        if size > maximum: break
        try:
            decode(prompts[:1],size)
            torch.cuda.synchronize()
            start=time.monotonic()
            outputs=decode(prompts,size)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
            if size == 0: reference = outputs
            trials.append(dict(batch=size, seconds=elapsed, match=outputs==reference))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            trials.append(dict(batch=size, seconds=None, match=False))
    viable=[trial for trial in trials if trial["match"]]
    if not viable: raise RuntimeError("Neither the reference nor vectorized constrained rollout fits")
    chosen=min(viable,key=lambda t:t["seconds"])["batch"]
    write(path/f"rollout-rank-{rank}.json",dict(trials=trials, batch=chosen, validation_rows=len(prompts)))
    def selected(items):
        lm.eval()
        try: return decode(items,chosen)
        finally: lm.train()
    return selected


def loss_for_group(engine, reference, corpus, idx, arm, cf, pool, prompt):
    row = corpus.queries["train"][idx]
    if len(pool) != 16 or len(set(pool)) != 16 or any(i < 0 or i >= len(corpus.paths) for i in pool):
        raise ValueError("Invalid or duplicate rollout")
    examples = [(prompt, corpus.paths[i]) for i in pool]
    with torch.no_grad():
        ref, spans = reference(examples)
        reward = (torch.as_tensor(rewards(pool, row["item"]), device="cuda") if arm == "rule"
                  else cf.score(arm, idx, pool))
        advantage = (reward - reward.mean()) / (reward.std(unbiased=False) + 1e-6)
    logp, sizes = engine(examples)
    if spans != sizes or sizes != [len(path) + 1 for _, path in examples]:
        raise ValueError("Policy and reference must score the same SID and EOS positions")
    lengths = torch.tensor(sizes, device=logp.device)
    # Each completion has equal weight, including those with an extra collision token.
    token_advantage = advantage.repeat_interleave(lengths, output_size=logp.numel())
    token_weight = lengths.reciprocal().repeat_interleave(lengths, output_size=logp.numel())
    # One optimizer update from each freshly generated beam, so the old ratio is one.
    ratio = (logp - logp.detach()).exp()
    delta = ref - logp
    kl = delta.exp() - delta - 1
    loss = ((-ratio * token_advantage + .001 * kl) * token_weight).sum() / len(pool)
    fingerprint = hashlib.sha256(np.asarray(pool, dtype="<i8").tobytes()).hexdigest()
    return loss, fingerprint


@torch.inference_mode()
def validation(policy, corpus, rank, world, smoke):
    policy.eval()
    allrows = corpus.queries["valid"][:64] if smoke else corpus.queries["valid"]
    value = torch.zeros(2, dtype=torch.float64, device="cuda")
    for i in range(rank * 4, len(allrows), 4 * world):
        subset = allrows[i:i + 4]
        logp, spans = policy([(corpus.prompt(row), corpus.paths[row["item"]]) for row in subset])
        value[0] -= logp.double().sum()
        value[1] += sum(spans)
    dist.all_reduce(value)
    policy.train()
    return float(value[0] / value[1])


def save_resume(engine, folder, step, runtime, rank):
    root = folder / "resume"
    tag = f"step-{step}"
    engine.save_checkpoint(str(root), tag=tag, client_state=runtime, save_latest=False)
    dist.barrier()
    if rank == 0:
        write(root / "committed.json", {"tag":tag})
        for sub in root.glob("step-*"):
            if sub.name != tag:
                shutil.rmtree(sub)
    dist.barrier()


def run(arm, seed, smoke, rank, world):
    import deepspeed
    import cfstudy.protocol as protocol
    from recstudy import search as search_lib, train as policy_lib
    sft = arm in SFT
    if seed not in SEEDS or sft and seed != 42:
        raise ValueError("SFT uses seed 42; RL uses seeds 42, 43, 44")
    path = run_dir(arm, seed, smoke)
    path.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0:
        lock = (path / "run.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dist.barrier()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    name = codebook(arm)
    upstream = read("experiments/upstream-gate.json")
    if not upstream["passed"] or digest(sid_path(name)) != upstream["arms"][name]["sid_sha256"]:
        raise ValueError("Verified codebook topology and SID roundtrip are required")
    if not smoke:
        from cfstudy.acceptance import verify
        if rank == 0:
            verify()
        dist.barrier()
    source = BASE if sft else run_dir("sft-balanced", 42, smoke) / "weights"
    tok = prepare_tokenizer(source, name)
    keys = data_key()
    common = json.dumps([digest(Path(__file__)),digest(protocol.__file__),digest(search_lib.__file__),
                         digest(policy_lib.__file__), keys, digest(sid_path(name))],sort_keys=True)
    source_hash = [weight_digest(source) if rank == 0 else None]
    dist.broadcast_object_list(source_hash, src=0)
    if not sft and source_hash[0] != read(source.parent/"trained.json")["weights_sha256"]:
        raise ValueError("Reference weights do not match the SFT receipt")
    cf = None
    reward_hash = None
    if arm in ("raw", "centered", "std"):
        receipt = read("experiments/cf/sasrec.json")
        if receipt["signature"]["inputs"] != keys:
            raise ValueError("Reward panel differs from the training panel")
        reward_hash = receipt["sha256"]["statistics.pt"]
        if digest(ROOT / "statistics.pt") != reward_hash:
            raise ValueError("Frozen reward statistics changed")
        cf = FrozenRewards("cuda")
    corpus = QueryCorpus(tok, name)
    if cf is not None and (len(cf.cache["item"]) != len(corpus.paths) or len(cf.cache["request"]) != len(corpus.queries["train"])):
        raise ValueError("CF requests or catalogue do not align")
    if sft:
        examples, length = corpus.sft_pairs()
        count = len(examples)
    else:
        count = len(corpus.queries["train"])
        length = None
    # Each RL update compares sixteen candidates for each of eight independent requests.
    batch = (4 if smoke else 128) if sft else (4 if smoke else 8)
    micro = 4 if sft else 1
    if batch < micro * world:
        micro = max(1, batch // world)
    if batch % (micro * world):
        raise ValueError("Choose a world size that divides the effective batch")
    accum = batch // (micro * world)
    epoch_steps = math.ceil(count / batch)
    steps = 100 if smoke else (epoch_steps * 4 if sft else 400)
    signature = hashlib.sha256(json.dumps([common, source_hash[0], arm, seed, reward_hash, batch, steps],
                                          sort_keys=True).encode()).hexdigest()
    if (path / "trained.json").exists():
        receipt = read(path / "trained.json")
        if signature != receipt["signature"] or weight_digest(path / "weights") != receipt["weights_sha256"]:
            raise ValueError("A completed run has a different signature")
        return
    lm = load_model(source, tok, True)
    policy = Policy(lm, tok.eos_token_id)
    lr = .0003 if sft else LRS[arm]
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=.01, fused=True)
    ds = {"train_batch_size":batch,"train_micro_batch_size_per_gpu":micro,"gradient_accumulation_steps":accum,
          "bf16":{"enabled":True},"gradient_clipping":1., "zero_allow_untested_optimizer":True,
          "zero_optimization":{"stage":2,"allgather_bucket_size":20_000_000,"reduce_bucket_size":20_000_000,
                               "contiguous_gradients":True}, "steps_per_print":10_000}
    engine, _, _, _ = deepspeed.initialize(model=policy, optimizer=optimizer, config=ds)
    reference = None if sft else Policy(load_model(source, tok, False), tok.eos_token_id)
    trie = Trie(corpus.paths, tok.eos_token_id)
    decode = None if sft else rollout_runner(lm,corpus,trie,batch//world,path,rank)
    engine.train()
    runtime = dict(signature=signature,world=world,step=0,validation=[],best=1e30,stale=0,
                   trace=[],session_seconds=0.)
    marker = path / "resume" / "committed.json"
    if marker.exists():
        tag = read(marker)["tag"]
        ck, saved = engine.load_checkpoint(str(marker.parent),tag=tag)
        if not ck or saved["signature"] != signature or saved["world"] != world:
            raise ValueError("Incompatible ZeRO resume state or world size")
        runtime = saved
    start = runtime["step"]
    begin = time.monotonic()
    old_seconds = runtime["session_seconds"]
    for step in range(start, steps):
        ids = batch_indices(seed, step, count, batch, sft)
        if sft:
            denom = sum(len(examples[int(i)][1]) + 1 for i in ids)
        metrics = torch.zeros(2, dtype=torch.float32, device="cuda")
        if sft:
            for group in engine.optimizer.param_groups:
                group["lr"] = lr * .5 * (1 + math.cos(math.pi * step / steps))
        trace_candidates = []
        if not sft:
            local_ids = ids[rank::world]
            local_prompts = [corpus.prompt(corpus.queries["train"][int(i)]) for i in local_ids]
            pools = decode(local_prompts)
        for j in range(accum):
            part = ids[(j*world+rank)*micro:(j*world+rank+1)*micro]
            if sft:
                logp,_ = engine([examples[int(i)] for i in (part if len(part) else ids[:1])])
                # ZeRO averages across ranks and accumulation slots; undo both for exact token weighting.
                loss = -logp.sum() * (world * accum / denom) * int(len(part) > 0)
            else:
                idx = int(part[0])
                loss, candidate_hash = loss_for_group(engine,reference,corpus,idx,arm,cf,pools[j],local_prompts[j])
                trace_candidates.append(candidate_hash)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm} non-finite objective at step {step}")
            engine.backward(loss)
            engine.step()
            metrics[0] += loss.detach()
            metrics[1] += int(len(part))
        dist.all_reduce(metrics)
        end = step + 1
        if step < 10:
            trace_group = [None] * world
            dist.all_gather_object(trace_group, trace_candidates)
            runtime["trace"].append(dict(step=end,
                          requests=hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest(),
                          candidates=hashlib.sha256(json.dumps(trace_group).encode()).hexdigest()))
        evaluate = sft and (end % epoch_steps == 0 or end == steps)
        if evaluate:
            val = validation(engine.module,corpus,rank,world,smoke)
            runtime["validation"].append(dict(step=end,nll=val))
            if val < runtime["best"]:
                runtime["best"],runtime["stale"] = val,0
                if rank == 0: export(path/"weights",lm,tok)
            else:
                runtime["stale"] += 1
        runtime["step"] = end
        runtime["session_seconds"] = old_seconds + time.monotonic() - begin
        if rank == 0 and (end % 5 == 0 or end == start + 1):
            write(path/"progress.json",dict(stage="train",arm=arm,seed=seed,done=end,total=steps,
                              loss=float(metrics[0])/(world*accum),requests=int(metrics[1]),
                              updates_per_second=(end-start)/max(time.monotonic()-begin,.001),
                              peak_gib=torch.cuda.max_memory_allocated()/2**30,updated=time.time()))
        stop = sft and not smoke and runtime["stale"] >= 2
        if not smoke and end < steps and not stop and (evaluate or end % (500 if sft else 100) == 0):
            save_resume(engine,path,end,runtime,rank)
        if stop: break
    if rank == 0:
        if not sft: export(path/"weights",lm,tok)
        write(path/"trained.json",dict(signature=signature,arm=arm,quantizer=name,seed=seed,smoke=smoke,
                 steps=runtime["step"],max_steps=steps,verified_unique_legal_candidates=0 if sft else 16,
                 invalid_candidates=0 if not sft else None,source_weights_sha256=source_hash[0],
                 weights_sha256=weight_digest(path/"weights"),reward_sha256=reward_hash,sid_sha256=digest(sid_path(name)),
                 data=keys,batch=batch,lr=lr,zero_stage=2,world=world,microbatch=micro,gradient_accumulation=accum,
                 max_length=512,length_gate=length,trainable_parameters=sum(p.numel() for p in lm.parameters()),
                 validation=runtime["validation"],first_ten=runtime["trace"],seconds=runtime["session_seconds"],
                 group=16 if not sft else None,kl=.001 if not sft else None,
                 peak_gib=torch.cuda.max_memory_allocated()/2**30))
        write(path/"progress.json",dict(stage="complete",arm=arm,seed=seed,done=runtime["step"],total=steps,
                                      early_stop=runtime["step"]<steps,updated=time.time()))
        if marker.parent.exists(): shutil.rmtree(marker.parent)
    dist.barrier()


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("arm", choices=(*SFT,*RL))
    cli.add_argument("seed",type=int)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        run(args.arm,args.seed,args.smoke,dist.get_rank(),dist.get_world_size())
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()

"""Resumable Beam-20 full-catalogue scoring for the CF-exposure experiment."""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from recstudy.data import read, write
from recstudy.search import Trie, tree_scores
from recstudy.train import weight_digest

ARMS = ('sft-balanced', 'sft-rqvae', 'rule', 'raw', 'centered', 'std')
WIDTH = 20
BLOCK = 64
CACHE = Path('work/cf-eval')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class BatchedBeam:
    """Compact per-depth transitions. Beam pruning sees full-vocabulary log probabilities."""
    def __init__(self, trie, device, pad, width=WIDTH):
        self.width = width
        self.pad = pad
        self.device = device
        self.tables = []
        if not 1 <= width <= len(trie.paths):
            raise ValueError('Beam width exceeds the catalogue')
        current = [0]
        for _ in range(trie.max_depth):
            degree = max(len(trie.edges[node]) for node in current)
            tokens = torch.zeros((len(current), degree), dtype=torch.long)
            children = torch.full_like(tokens, -1)
            carry = torch.full((len(current),), -1, dtype=torch.long)
            following = []
            for j, node in enumerate(current):
                if node in trie.item:
                    carry[j] = len(following)
                    following.append(node)
                for k, (token, child) in enumerate(trie.edges[node].items()):
                    tokens[j, k] = token
                    children[j, k] = len(following)
                    following.append(child)
            self.tables.append((tokens.to(device), children.to(device), carry.to(device)))
            current = following
        self.items = torch.tensor([trie.item[node] for node in current], device=device)

    @torch.inference_mode()
    def __call__(self, lm, prompts):
        batch = len(prompts)
        length = max(map(len, prompts))
        ids = torch.tensor([[self.pad] * (length-len(p)) + p for p in prompts], device=self.device)
        lengths = torch.tensor([len(p) for p in prompts], device=self.device)
        mask = torch.arange(length, device=self.device)[None, :] >= length - lengths[:, None]
        position = (mask.long().cumsum(1)-1).clamp_min(0)
        result = lm(input_ids=ids, attention_mask=mask, position_ids=position,
                    use_cache=True, logits_to_keep=1)
        nodes = torch.zeros((batch, 1), dtype=torch.long, device=self.device)
        scores = torch.zeros_like(nodes, dtype=torch.float32)
        for depth, (tokens, children, carry) in enumerate(self.tables):
            frontier = nodes.shape[1]
            local_tokens = tokens[nodes]
            next_nodes = children[nodes]
            lp = result.logits[:, -1].float().log_softmax(-1)
            edge_lp = lp.gather(1, local_tokens.flatten(0, 1)).reshape(local_tokens.shape)
            choices = (scores[:, :, None]+edge_lp).masked_fill(next_nodes < 0, -torch.inf)
            # Finished shorter SIDs compete at their existing score, after live edges on ties.
            new_edges = choices.shape[1] * choices.shape[2]
            carried = carry[nodes]
            choices = torch.cat((choices.flatten(1), scores.masked_fill(carried < 0, -torch.inf)), 1)
            keep = choices.argsort(descending=True, stable=True)[:, :self.width]
            scores = choices.gather(1, keep)
            nodes = torch.cat((next_nodes.flatten(1), carried), 1).gather(1, keep)
            if depth+1 == len(self.tables):
                if not torch.isfinite(scores).all() or (nodes < 0).any():
                    raise ValueError('Incomplete beam or nonfinite score')
                items = self.items[nodes]
                by_item = items.argsort(stable=True)
                by_score = scores.gather(1, by_item).argsort(descending=True, stable=True)
                return items.gather(1, by_item.gather(1, by_score)).tolist()
            parent = torch.where(keep < new_edges, keep // tokens.shape[1], keep-new_edges)
            parent += torch.arange(batch, device=self.device)[:, None] * frontier
            parent = parent.flatten()
            cache = result.past_key_values
            cache.reorder_cache(parent)
            mask = mask.index_select(0, parent)
            position = mask.long().sum(1, keepdim=True)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            padded = torch.full_like(carried, self.pad)
            ids = torch.cat((local_tokens.flatten(1), padded), 1).gather(1, keep).reshape(-1, 1)
            del result, lp
            result = lm(input_ids=ids, attention_mask=mask, position_ids=position,
                        past_key_values=cache, use_cache=True, logits_to_keep=1)


def checked_ranking(result, size):
    if len(result) != WIDTH or len(set(result)) != WIDTH or any(i < 0 or i >= size for i in result):
        raise ValueError('Beam emitted an invalid or duplicated item')
    return result


def choose_batch(lm, trie, beam, prompts, cap):
    if not prompts:
        raise ValueError('Empty validation split')
    def reference(prompt):
        return tree_scores(lm, trie, prompt, width=WIDTH).tolist()
    baseline = [reference(p) for p in prompts]
    trials = []
    for size in (1, 2, 4, 8, 16):
        if size > cap or size > len(prompts):
            break
        try:
            beam(lm, prompts[:size])
            torch.cuda.synchronize()
            start = time.monotonic()
            result = []
            for first in range(0, len(prompts), size):
                result.extend(beam(lm, prompts[first:first+size]))
            torch.cuda.synchronize()
            trials.append(dict(batch=size, matches=result == baseline,
                               requests_s=len(prompts)/(time.monotonic()-start)))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            trials.append(dict(batch=size, matches=False, error='oom'))
            break
    match = [row for row in trials if row['matches']]
    return (max(match, key=lambda r: r['requests_s'])['batch'] if match else 0), trials


def signature(checkpoint, receipt, quantizer, arm, seed, shards):
    weights = weight_digest(checkpoint)
    if (receipt['arm'],receipt['seed'],receipt['quantizer'],receipt['smoke']) != (arm,seed,quantizer,False):
        raise ValueError('Checkpoint receipt is for a different training run')
    if weights != receipt['weights_sha256']:
        raise ValueError('Training receipt and checkpoint digest disagree')
    sid = Path('work/quant/full')/quantizer/'sid.json'
    if digest(sid) != receipt['sid_sha256']:
        raise ValueError('Frozen codebook differs from training')
    import cfstudy.protocol as protocol
    files = [Path('work/data') / name for name in ('train.jsonl','valid.jsonl','test.jsonl','items.jsonl')]
    files.extend([sid, Path(protocol.__file__), Path(__file__),
                  checkpoint/'tokenizer.json', checkpoint/'config.json'])
    return dict(version=1, arm=arm, seed=seed, width=WIDTH, shards=shards, weights=weights,
                source={str(p if p.name not in ('protocol.py','evaluation.py') else p.name):digest(p) for p in files})


def evaluate(args):
    from cfstudy.protocol import QueryCorpus
    from cfstudy.eval_prompts import prompt_cache
    quantizer = 'rqvae' if args.arm == 'sft-rqvae' else 'balanced'
    if args.quantizer and args.quantizer != quantizer:
        raise ValueError('Arm and quantizer disagree')
    if args.seed not in ((42,) if args.arm.startswith('sft-') else (42,43,44)):
        raise ValueError('Invalid arm/seed combination')
    if not 0 <= args.shard < args.shards or args.max_batch < 1:
        raise ValueError('Invalid shard count or batch cap')
    run = Path('work/cf/runs') / f'{args.arm}-{args.seed}'
    checkpoint = args.checkpoint or run/'weights'
    identity = signature(checkpoint, read(run/'trained.json'), quantizer, args.arm, args.seed, args.shards)
    dest = CACHE / run.name / f'shard-{args.shard:03d}'
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'worker.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        existing = dest/'identity.json'
        if existing.exists() and read(existing) != identity:
            raise ValueError(f'Stale evaluation data in {dest}')
        write(existing, identity)
        if (dest/'done.json').is_file():
            return
        tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        lm = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16,
                attn_implementation='sdpa', local_files_only=True).to('cuda').eval()
        corpus = QueryCorpus(tok, quantizer, splits=('valid','test'))
        trie = Trie(corpus.paths, tok.eos_token_id)
        device = lm.device
        beam = BatchedBeam(trie, device, tok.eos_token_id)
        test = corpus.queries['test']
        test_prompts = prompt_cache(corpus, 'test')
        indices = list(range(args.shard, len(test), args.shards))
        policy_path = dest/'policy.json'
        if policy_path.exists():
            batch = read(policy_path)['batch']
        else:
            prompts = [corpus.prompt(row) for row in corpus.queries['valid'][:16]]
            batch, trials = choose_batch(lm, trie, beam, prompts, args.max_batch)
            write(policy_path, dict(batch=batch, trials=trials, device=torch.cuda.get_device_name()))
        start = time.monotonic()
        new = 0
        for first in range(0, len(indices), BLOCK):
            ids = indices[first:first+BLOCK]
            path = dest/f'block-{first:07d}.json'
            if path.exists():
                if [r['request'] for r in read(path)] != ids:
                    raise ValueError(f'Stale shard block {path}')
                continue
            output = []
            while len(output) < len(ids):
                chunk = ids[len(output):len(output)+max(1,batch)]
                prompts = [test_prompts[i][0] for i in chunk]
                try:
                    rankings = beam(lm, prompts) if batch else [tree_scores(lm,trie,prompts[0],width=WIDTH).tolist()]
                except torch.cuda.OutOfMemoryError:
                    if batch <= 1:
                        raise
                    torch.cuda.empty_cache()
                    batch //= 2
                    continue
                for i, ranking in zip(chunk, rankings, strict=True):
                    output.append(dict(request=i, user=test[i]['user'], target=test[i]['item'],
                                       ranking=checked_ranking(ranking,len(corpus.paths))))
            write(path, output)
            new += len(ids)
            write(dest/'progress.json',dict(done=first+len(ids), total=len(indices), batch=batch,
                    completed=time.time(), requests_s=new/(time.monotonic()-start), stage='Beam-20'))
        write(dest/'done.json',dict(rows=len(indices), test_rows=len(test), cc=0, shard=args.shard,
                                   shards=args.shards, completed=time.time()))


def start_panel_statistics(args):
    run = f'{args.arm}-{args.seed}'
    if not all((CACHE/run/f'shard-{i:03d}'/'done.json').is_file() for i in range(args.shards)):
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with (CACHE/run/'statistics.log').open('a') as log:
        subprocess.Popen([sys.executable,'-m','cfstudy.report','--prepare-panel',args.arm,str(args.seed),
                          '--shards',str(args.shards),'--workers',str(min(12,len(os.sched_getaffinity(0))))],
                         env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--arm', choices=ARMS, required=True)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--shard', type=int, default=0)
    cli.add_argument('--shards', type=int, default=1)
    cli.add_argument('--max-batch', type=int, default=16)
    cli.add_argument('--quantizer', choices=('balanced','rqvae'))
    cli.add_argument('--checkpoint', type=Path)
    args = cli.parse_args()
    evaluate(args)
    start_panel_statistics(args)

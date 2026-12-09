"""Fit one SASRec on train prefixes, freeze its reward and calibrate over 4,000 train histories."""
import fcntl
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cfstudy.protocol import DATA, ROOT, data_key, digest
from recstudy.data import rows, read, write


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    with tmp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(tmp, path)


class SASRec(nn.Module):
    def __init__(self, count, width=64):
        super().__init__()
        self.item = nn.Embedding(count + 1, width, padding_idx=0)
        self.position = nn.Embedding(10, width)
        self.drop = nn.Dropout(.1)
        layer = nn.TransformerEncoderLayer(width, 2, width * 4, .1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.register_buffer("causal", torch.ones(10, 10, dtype=torch.bool).triu(1), persistent=False)
        nn.init.normal_(self.item.weight, std=.02)
        nn.init.normal_(self.position.weight, std=.02)
        for block in self.encoder.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            for m in [block.self_attn.out_proj, block.linear1, block.linear2]:
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, history):
        alive = history.ne(0)
        seq = self.drop(self.item(history) * math.sqrt(self.item.embedding_dim)
                        + self.position(torch.arange(history.shape[1], device=history.device)))
        states = self.encoder(seq, mask=self.causal, src_key_padding_mask=~alive)
        end = alive.sum(-1) - 1
        return self.norm(states[torch.arange(len(history), device=history.device), end])


def tensors(records, count, device):
    result = np.zeros((len(records), 10), np.int64)
    labels = np.empty(len(records), np.int64)
    for i, row in enumerate(records):
        hist = row["history"][-10:]
        target = row["item"]
        if not hist or min(hist) < 0 or max(hist) >= count or not 0 <= target < count:
            raise ValueError("Unexpected catalogue ID")
        result[i, :len(hist)] = np.asarray(hist) + 1
        labels[i] = target
    return torch.from_numpy(result).to(device), torch.from_numpy(labels).to(device)


@torch.no_grad()
def evaluate(model, h, y):
    nll = 0.
    for start in range(0, len(y), 512):
        logits = model(h[start:start + 512]) @ model.item.weight[1:].T
        nll += nn.functional.cross_entropy(logits, y[start:start+512], reduction="sum").item()
    return nll / len(y)


def calibrate(vectors, weights, indices):
    # Float64 reductions keep the estimate reliable at very small item variances.
    total = torch.zeros(len(weights), dtype=torch.float64, device=weights.device)
    second = torch.zeros_like(total)
    for ix in indices.split(256):
        logits = (vectors[ix] @ weights.T).double()
        total += logits.sum(0)
        second += logits.square().sum(0)
    mean = total / len(indices)
    std = ((second / len(indices) - mean.square()).clamp_min(0.)).sqrt()
    s0 = torch.quantile(std, .1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or s0 <= 0:
        raise ValueError("The 10th-percentile scale floor must be finite and positive")
    return mean.float(), std.float(), float(s0)


class FrozenRewards:
    def __init__(self, device):
        self.cache = torch.load(ROOT / "statistics.pt", weights_only=True, map_location=device)

    def score(self, arm, row_id, candidates):
        c = self.cache
        items = torch.as_tensor(candidates, device=c["mean"].device, dtype=torch.long)
        raw = c["item"][items] @ c["request"][row_id]
        if arm == "raw":
            return raw
        centered = raw - c["mean"][items]
        if arm == "centered":
            return centered
        if arm == "std":
            return centered / c["std"][items].clamp_min(c["s0"])
        raise ValueError(arm)


def train():
    device = torch.device("cuda")
    torch.manual_seed(42)
    keys = data_key()
    signature = {"inputs": keys, "code": digest(__file__), "seed": 42, "M":4000}
    path = Path("experiments/cf/sasrec.json")
    if path.exists():
        receipt = read(path)
        if receipt["signature"] != signature:
            raise ValueError("SASRec signature changed")
        if all(digest(ROOT / k) == v for k,v in receipt["sha256"].items()):
            return
        raise ValueError("SASRec or frozen reward file changed")
    count = len(rows(DATA / "items.jsonl"))
    h, y = tensors(rows(DATA / "train.jsonl"), count, device)
    vh, vy = tensors(rows(DATA / "valid.jsonl"), count, device)
    if len(y) < 4000:
        raise ValueError("4,000 distinct training requests required")
    model = SASRec(count).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best = math.inf
    stale = start = 0
    records = []
    resume = ROOT / "sasrec-resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=True)
        if state["signature"] != signature: raise ValueError("SASRec resume mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best, stale, start, records = state["runtime"]
    for epoch in range(start, 12):
        if stale >= 2: break
        torch.manual_seed(42 + epoch)
        permutation = torch.randperm(len(y), device=device)
        model.train()
        for i, idx in enumerate(permutation.split(512)):
            logits = model(h[idx]) @ model.item.weight[1:].T
            loss = nn.functional.cross_entropy(logits, y[idx])
            if not torch.isfinite(loss): raise FloatingPointError("SASRec nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if i % 25 == 0:
                write(ROOT/"sasrec-progress.json", dict(stage="fit",done=epoch*len(y)+min(i*512+len(idx),len(y)),
                      total=12*len(y),validation_nll=records[-1] if records else None,updated=time.time()))
        model.eval()
        val = evaluate(model, vh, vy)
        records.append(val)
        if val < best:
            best, stale = val, 0
            save(ROOT / "sasrec.pt",dict(model=model.state_dict(), items=count,signature=signature))
        else:
            stale += 1
        save(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),signature=signature,
                         runtime=(best,stale,epoch+1,records)))
    model.load_state_dict(torch.load(ROOT/"sasrec.pt",map_location=device,weights_only=True)["model"])
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        vectors = torch.cat([model(hs) for hs in h.split(512)])
        weights = model.item.weight[1:]
        sample = np.random.default_rng(42).choice(len(y),4000,replace=False)
        ix = torch.from_numpy(sample).to(device)
        mean,std,s0 = calibrate(vectors,weights,ix)
        save(ROOT/"statistics.pt",dict(request=vectors.cpu(),item=weights.cpu(),mean=mean.cpu(),std=std.cpu(),
                                       s0=s0,sample=ix.cpu(),signature=signature))
    write(path,dict(signature=signature,items=count,train_rows=len(y),valid_rows=len(vy),validation_nll=records,
                    best_validation_nll=best,epochs=len(records),batch=512,width=64,blocks=2,heads=2,
                    optimizer="AdamW",lr=.001,patience=2,s0=s0,sigma_ddof=0,
                    sample_sha256=hashlib.sha256(sample.astype("<i8").tobytes()).hexdigest(),
                    sha256={n:digest(ROOT/n) for n in ["statistics.pt","sasrec.pt"]}))
    write(ROOT/"sasrec-progress.json",dict(stage="complete",done=len(y),total=len(y),updated=time.time()))
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"sasrec.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train()

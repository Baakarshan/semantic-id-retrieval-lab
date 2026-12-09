"""Training and inference share catalogue order, prompts and response-preserving tokenization."""
import hashlib
import json
from pathlib import Path

import numpy as np

from recstudy.data import read, rows, write, Corpus
from recstudy.token_cache import materialize

DATA = Path("work/data")
BASE = Path("work/assets/base")
ROOT = Path("work/cf")
CUTOFF = 512
SEEDS = (42, 43, 44)
SFT = ("sft-balanced", "sft-rqvae")
RL = ("rule", "raw", "centered", "std")
LRS = {"rule": 1e-6, "raw": 3e-7, "centered": 3e-7, "std": 1e-6}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def data_key():
    manifest = read(DATA / "complete.json")
    if manifest.get("min_user", 0) < 5 or manifest.get("min_item", 0) < 5 or manifest.get("history_max") != 10:
        raise ValueError("Missing verified 5-core panel with history length 10")
    actual = {name: digest(DATA / name) for name in ("items.jsonl", "train.jsonl", "valid.jsonl")}
    if any(manifest["hash"].get(k) != v for k,v in actual.items()):
        raise ValueError("Data do not match the completed 5-core preprocessing manifest")
    return actual


def codebook(arm):
    return "rqvae" if arm == "sft-rqvae" else "balanced"


def sid_path(name):
    return Path("work/quant/full") / name / "sid.json"


def run_dir(arm, seed, smoke=False):
    return ROOT / ("smoke" if smoke else "runs") / f"{arm}-{seed}"


def prepare_tokenizer(source, quantizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    paths = read(sid_path(quantizer))
    names = sorted({token for path in paths for token in path} |
                   {f"<{layer}_{n}>" for layer in "abc" for n in range(256)})
    tok.add_tokens(names, special_tokens=False)
    if tok.eos_token_id is None:
        raise ValueError("Missing EOS")
    return tok


class QueryCorpus:
    def __init__(self, tokenizer, quantizer, splits=("train", "valid")):
        self.tok = tokenizer
        self.quantizer = quantizer
        raw = read(sid_path(quantizer))
        self.paths = [tokenizer.convert_tokens_to_ids(p) for p in raw]
        self.names = ["".join(p) for p in raw]
        if len(set(map(tuple, self.paths))) != len(raw):
            raise ValueError("SID is not an injective catalogue index")
        tokens = tokenizer(self.names, add_special_tokens=False)["input_ids"]
        if tokens != self.paths or any(len(p) not in (3, 4) for p in tokens):
            raise ValueError("The tokenizer must recover three code positions and any collision suffix")
        self.items = rows(DATA / "items.jsonl")
        if [r["item"] for r in self.items] != list(range(len(raw))):
            raise ValueError("SASRec and language-model catalogue IDs are not aligned")
        self.queries = {split: rows(DATA / f"{split}.jsonl") for split in splits}

    def instruction(self, row, fusion=False):
        history = row["history"][-10:]
        if fusion:
            titles = [f"{self.items[i]['title']} {self.names[i]}" for i in history]
            return Corpus.instruction_text("; ".join(titles),
                                           "Use the titles and semantic IDs to predict the next item's semantic ID.")
        ids = ", ".join(self.names[i] for i in history)
        return Corpus.instruction_text(f"The user has interacted with items {ids} in chronological order.",
                                       "Predict the semantic ID of the next item.")

    def prompt(self, row):
        ids = self.tok.encode(self.instruction(row), add_special_tokens=False)
        return ids[-(CUTOFF - 5):]

    def sft_pairs(self):
        requests = self.queries["train"]
        seen = sorted({i for row in requests for i in [*row["history"], row["item"]]})
        count, lookups = len(requests), 2 * len(seen)
        histogram = {}
        clipped = 0
        def examples(start, end):
            nonlocal clipped
            prompts, targets, title_rows = [], [], []
            for j in range(start, end):
                if j < count or j >= count + lookups:
                    fusion = j >= count + lookups
                    row = requests[j - count - lookups if fusion else j]
                    prompts.append(self.instruction(row, fusion))
                    targets.append(self.paths[row["item"]])
                else:
                    offset = j - count
                    item = seen[offset // 2]
                    title = self.items[item]["title"]
                    if offset % 2:
                        prompts.append(Corpus.instruction_text(self.names[item], "Give the product title."))
                        title_rows.append((len(targets), title))
                        targets.append(None)
                    else:
                        prompts.append(Corpus.instruction_text(title, "Identify the product by its semantic ID."))
                        targets.append(self.paths[item])
            inputs = self.tok(prompts, add_special_tokens=False)["input_ids"]
            if title_rows:
                title_ids = self.tok([t for _, t in title_rows], add_special_tokens=False)["input_ids"]
                for (idx, _), ids in zip(title_rows, title_ids):
                    targets[idx] = ids[:CUTOFF - 2]
            result = []
            for p, t in zip(inputs, targets):
                histogram[len(p)] = histogram.get(len(p), 0) + 1
                room = CUTOFF - len(t) - 1
                clipped += int(len(p) > room)
                pair = (p[-room:], t)
                if not p or not t or len(pair[0]) + len(t) + 1 > CUTOFF:
                    raise ValueError("A supervised response cannot fit")
                result.append(pair)
            return result

        signature = hashlib.sha256(json.dumps([data_key(), digest(sid_path(self.quantizer)), digest(__file__),
                   self.tok.backend_tokenizer.to_str()], sort_keys=True).encode()).hexdigest()
        dest = ROOT / "tokens" / signature
        gate = dest / "length.json"
        # Hold a separate lock until the accompanying histogram is committed.
        import fcntl
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "gate.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not gate.exists():
                (dest / "index.npy").unlink(missing_ok=True)
            total = 2 * count + lookups
            pairs = materialize(dest, examples, total)
            if histogram:
                lengths = sorted(histogram)
                p99 = lengths[np.searchsorted(np.cumsum([histogram[n] for n in lengths]), np.ceil(.99 * total))]
                write(gate, dict(quantizer=self.quantizer, cutoff=CUTOFF, examples=total,
                          prompt_p99_untruncated=int(p99), prompt_max=max(lengths),
                          prompts_left_truncated=clipped, truncated_target_sids=0,
                          signature=signature, tasks={"sequence":count, "bidirectional_title":lookups,"fusion":count}))
            return pairs, read(gate)

"""Print the same test request under each seed-42 policy on the training server."""
import argparse
import json
import numpy as np
import torch
from .data import Corpus
from .search import Trie, tree_scores
from .train import directory, setup


def inspect(request):
    baseline_ids = None
    for arm in ("sft", "grpo", "anchor"):
        lm, tokenizer = setup(directory(arm, 42, False) / "weights", arm)
        data = Corpus(tokenizer, arm)
        row = data.queries["test"][request]
        scores = tree_scores(lm.eval(), Trie(data.paths, tokenizer.eos_token_id), data.prompt(row))
        ordered = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(ordered), dtype=int)
        ranks[ordered] = np.arange(1, len(ordered) + 1)
        if baseline_ids is None:
            baseline_ids = ordered[:500].copy()
        print(json.dumps({
            "request": request, "arm": arm, "target_rank": int(ranks[row["item"]]),
            "top20": [{"rank": r + 1, "item": int(i), "title": data.items[i]["title"],
                       "log_probability": float(scores[i])} for r, i in enumerate(ordered[:20])],
            "sft_top500_displaced": [int(i) for i in baseline_ids if ranks[i] > 500],
        }, ensure_ascii=False))
        del lm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("request", type=int)
    inspect(ap.parse_args().request)

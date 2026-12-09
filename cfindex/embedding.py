"""Encode title, categories and description in resumable, world-size-independent chunks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from prepare import atomic
from quantizer.embedding import write_npz

ROOT = Path("work/embedding")
CHUNK = 256


def inputs():
    dataset = Path("work/data/items.jsonl")
    items = [json.loads(line) for line in dataset.open()]
    assert all(i == r["item"] for i, r in enumerate(items))
    signature = hashlib.sha256(
        dataset.read_bytes()
        + Path("configs/hub-lock.json").read_bytes()
        + b"cf:text-title-category-description:512:normalized-2560:v1"
    ).hexdigest()
    folder = ROOT / signature
    folder.mkdir(parents=True, exist_ok=True)
    return items, signature, folder


def read_chunk(path, signature, ids):
    with np.load(path, allow_pickle=False) as f:
        x = f["embedding"]
        if (
            str(f["signature"]) != signature
            or not np.array_equal(f["indices"], ids)
            or x.shape != (len(ids), 2560)
        ):
            raise ValueError(f"Invalid embedding shard {path}")
        if (
            not np.isfinite(x).all()
            or np.max(abs(np.linalg.norm(x, axis=1) - 1)) > 1e-4
        ):
            raise ValueError("Unnormalized embedding")
        return x


@torch.inference_mode()
def run(rank, world, limit=None):
    items, sig, folder = inputs()
    starts = [s for s in range(0, len(items), CHUNK) if s // CHUNK % world == rank]
    pending = [s for s in starts if not (folder / f"{s}.npz").is_file()]
    if not pending:
        return
    model_path = Path(os.environ.get("CF_EMBED_MODEL", "work/assets/embedding"))
    specs = [
        v
        for v in json.loads(Path("configs/hub-lock.json").read_text())
        if v["group"] == "embedding"
    ]
    for v in specs:
        file = model_path / v["path"]
        if (
            file.stat().st_size != v["size"]
            or Path(str(file) + ".verified").read_text().strip() != v["digest"]
        ):
            raise ValueError(f"Incomplete frozen model {file.name}")
    tok = AutoTokenizer.from_pretrained(
        model_path, padding_side="left", local_files_only=True
    )
    lm = (
        AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )

    def forward(texts):
        data = tok(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(lm.device)
        result = lm(**data, use_cache=False).last_hidden_state[:, -1, :].float()
        return torch.nn.functional.normalize(result, dim=1).cpu().numpy()

    def texts_for(ids):
        return [
            " ".join(
                t
                for t in (
                    items[i]["title"],
                    items[i]["category"],
                    items[i]["description"],
                )
                if t
            )
            for i in ids
        ]

    probe = texts_for(range(min(64, len(items))))
    forward(probe[:1])
    trials = []
    for batch in (4, 8, 16, 32, 64):
        try:
            begin = time.perf_counter()
            values = np.vstack(
                [forward(probe[s : s + batch]) for s in range(0, len(probe), batch)]
            )
            if not trials:
                reference = values
            if (reference * values).sum(axis=1).min() >= 0.999:
                trials.append((len(probe) / (time.perf_counter() - begin), batch))
        except torch.cuda.OutOfMemoryError:
            break
    if not trials:
        raise ValueError("No viable embedding batch")
    batch = max(trials)[1]
    for s in pending[:limit]:
        ids = np.arange(s, min(s + CHUNK, len(items)))
        texts = texts_for(ids)
        rows = []
        while sum(map(len, rows)) < len(ids):
            offset = sum(map(len, rows))
            try:
                rows.append(forward(texts[offset : offset + batch]))
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                torch.cuda.empty_cache()
        path = folder / f"{s}.npz"
        write_npz(path, indices=ids, signature=np.array(sig), embedding=np.vstack(rows))
        read_chunk(path, sig, ids)
        done = sum(min(CHUNK, len(items) - int(p.stem)) for p in folder.glob("*.npz"))
        atomic(
            ROOT / f"progress-{rank}.json",
            dict(
                stage="embedding",
                done=done,
                total=len(items),
                updated=time.time(),
                batch=batch,
                trials=trials,
                signature=sig,
            ),
        )
        print(f"embedding {done}/{len(items)} device {rank} batch {batch}", flush=True)


def merge():
    items, sig, folder = inputs()
    blocks = [
        read_chunk(folder / f"{s}.npz", sig, np.arange(s, min(s + CHUNK, len(items))))
        for s in range(0, len(items), CHUNK)
    ]
    write_npz(
        ROOT / "catalog.npz", embedding=np.vstack(blocks), signature=np.array(sig)
    )
    atomic(
        "experiments/embedding_summary.json",
        dict(
            items=len(items),
            dimensions=2560,
            signature=sig,
            model="Qwen/Qwen3-Embedding-4B",
            fields=["title", "category", "description"],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["run", "merge"])
    cli.add_argument("--rank", type=int, default=0)
    cli.add_argument("--world", type=int, default=1)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    if args.action == "run":
        run(args.rank, args.world, args.limit)
    else:
        merge()

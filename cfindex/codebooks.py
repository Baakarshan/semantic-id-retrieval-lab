"""Four MiniOneRec indexes fit exclusively on training-window catalogue items."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import pairwise_distances_argmin
from threadpoolctl import threadpool_limits
from prepare import atomic
from quantizer.train import canonical_paths, save_binary
from cfindex.gates import ARMS, additive_reconstruction, diagnostics, publish
from cfindex.sources import ensure
from cfindex.panel import sha


def progress(folder, stage, done, total, **extra):
    atomic(
        folder / "progress.json",
        dict(stage=stage, done=done, total=total, updated=time.time(), **extra),
    )


def balanced(data, train, folder, signature):
    from k_means_constrained import KMeansConstrained

    residual = data.copy()
    codes = []
    books = {}
    k = 256
    for depth in range(3):
        path = folder / f"level-{depth}.npz"
        if path.exists():
            with np.load(path) as saved:
                if str(saved["signature"]) != signature:
                    raise ValueError("Stale constrained fit")
                ids, centers = saved["indices"], saved["centers"]
        else:
            n = len(train)
            seed = int(np.random.RandomState(42 + depth).randint(0, 2**31 - 1))
            # Three independent upstream initializations, same exact capacity constraints.
            fit = KMeansConstrained(
                n_clusters=k,
                size_min=max(1, n // k - 1),
                size_max=n // k + 1,
                max_iter=100,
                tol=1e-4,
                random_state=seed,
                n_init=3,
                n_jobs=3,
            )
            labels = fit.fit_predict(residual[train])
            centers = fit.cluster_centers_
            ids = pairwise_distances_argmin(residual, centers)
            ids[train] = labels
            counts = np.bincount(ids[train], minlength=k)
            if counts.min() < max(1, n // k - 1) or counts.max() > n // k + 1:
                raise ValueError("Capacity invariant failed")
            save_binary(
                path,
                lambda f: np.savez(
                    f, indices=ids, centers=centers, signature=signature
                ),
            )
        books[f"codebook_{depth}"] = centers
        residual -= centers[ids]
        codes.append(ids)
        progress(folder, "constrained-residual-kmeans", depth + 1, 3)
    save_binary(folder / "codebooks.npz", lambda f: np.savez(f, **books))
    return (
        np.stack(codes, axis=1),
        float(np.square(residual).mean()),
        dict(reconstruction="centroid_sum", n_init=3, n_fit=len(train)),
    )


class ResidualEncoder(nn.Module):
    def __init__(self, fc):
        super().__init__()
        self.mlp = fc

    def forward(self, x):
        return x + self.mlp(x)


def neural(data, fit, val, folder, signature, arm):
    from models.rqvae import RQVAE

    torch.manual_seed(2024)
    np.random.seed(2024)
    device = torch.device("cuda")
    plus = arm == "rqkmeans_plus"
    width = data.shape[1]
    eps = [0.0, 0.0, 0.0] if plus else [0.0, 0.0, 0.003]
    model = RQVAE(
        in_dim=width,
        num_emb_list=[256] * 3,
        e_dim=width if plus else 32,
        layers=[2048, 1024, 512, 256, 128, 64],
        dropout_prob=0.0,
        bn=False,
        kmeans_init=not plus,
        kmeans_iters=100,
        sk_epsilons=eps,
        sk_iters=50,
    ).to(device)
    if plus:
        model.encoder = ResidualEncoder(model.encoder)
        last = [m for m in model.encoder.mlp.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad(), np.load(folder.parent / "balanced/codebooks.npz") as warm:
            for i, layer in enumerate(model.rq.vq_layers):
                layer.embedding.weight.copy_(torch.from_numpy(warm[f"codebook_{i}"]))
                layer.initted = True
    values = torch.from_numpy(data).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4 if plus else 1e-3, weight_decay=0
    )
    checkpoint = folder / "resume.pt"
    best = 1e30
    best_collisions = len(val)
    best_epoch = 0
    start = 0
    # A physical epoch is one complete pass over the training item split.
    max_epochs = 2000
    batch_size = 2048 if plus else 20480
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Stale VQ checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for layer in model.rq.vq_layers:
            layer.initted = True
        start, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]
        best_collisions = state["best_collisions"]
        del state
    batches_per_epoch = (len(fit) + batch_size - 1) // batch_size
    for epoch in range(start + 1, max_epochs + 1):
        if epoch - 1 - best_epoch >= 100:
            break
        model.train()
        ordered = np.random.default_rng(2024 + epoch).permutation(fit)
        for off in range(0, len(ordered), batch_size):
            step = (epoch - 1) * batches_per_epoch + off // batch_size
            optimizer.param_groups[0]["lr"] = (1e-4 if plus else 1e-3) * min(
                1.0, step / (50 * batches_per_epoch)
            )
            x = values[ordered[off : off + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            out, penalty, _ = model(x)
            loss, _ = model.compute_loss(out, penalty, x)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite RQ training")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                x = values[val]
                predicted, _, codes = model(x, use_sk=False)
                val_mse = float((predicted - x).square().mean())
                collisions = len(val) - len(torch.unique(codes, dim=0))
            if collisions < best_collisions or (
                collisions == best_collisions and val_mse < best * (1 - 1e-5)
            ):
                best_collisions = collisions
                best, best_epoch = val_mse, epoch
                save_binary(
                    folder / "best.pt", lambda f: torch.save(model.state_dict(), f)
                )
            save_binary(
                checkpoint,
                lambda f: torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        signature=signature,
                        epoch=epoch,
                        best=best,
                        best_collisions=best_collisions,
                        best_epoch=best_epoch,
                    ),
                    f,
                ),
            )
            progress(
                folder,
                arm,
                epoch,
                max_epochs,
                validation_mse=val_mse,
                best_epoch=best_epoch,
            )
    model.load_state_dict(
        torch.load(folder / "best.pt", weights_only=True, map_location=device)
    )
    model.eval()
    blocks = []
    squared = 0.0
    with torch.no_grad():
        for x in values.split(256):
            out, _, ids = model(x, use_sk=False)
            blocks.append(ids.cpu().numpy())
            squared += float((out - x).square().sum())
    return (
        np.concatenate(blocks),
        squared / data.size,
        dict(
            reconstruction="official_decoder",
            validation_mse=best,
            validation_collisions=best_collisions,
            selection="fewest held-out triple collisions, then minimum held-out reconstruction MSE",
            seed=2024,
            warmup_epochs=50,
            gradient_clip=1.0,
            best_epoch=best_epoch,
            fit_items=len(fit),
            validation_items=len(val),
            kmeans_init=not plus,
            sk_epsilons=eps,
            warmstart="balanced" if plus else None,
            epochs_max=max_epochs,
            patience_epochs=100,
        ),
    )


def train_arm(arm):
    rq = ensure()
    sys.path.insert(0, str(rq))
    with np.load("work/embedding/catalog.npz") as cache:
        data = cache["embedding"]
        embedding_signature = str(cache["signature"])
    if data.shape[1] != 2560:
        raise ValueError("Embedding width mismatch")
    train = np.array(
        json.loads(Path("work/data/train_items.json").read_text()), dtype=np.int64
    )
    folder = Path("work/quant/full") / arm
    folder.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(
        (
            embedding_signature
            + arm
            + sha(__file__)
            + sha("configs/cf-upstream-sha256.json")
        ).encode()
        + train.tobytes()
    ).hexdigest()
    if (folder / "metrics.json").exists():
        m = json.loads((folder / "metrics.json").read_text())
        if m["signature"] != signature or m["sid_sha256"] != sha(folder / "sid.json"):
            raise ValueError("Stale SID receipt")
        return
    ids = np.random.default_rng(42).permutation(train)
    val, fit = ids[: min(512, len(ids) // 10)], ids[min(512, len(ids) // 10) :]
    progress(folder, arm, 0, 3 if arm == "balanced" else 1)
    if arm == "balanced":
        with threadpool_limits(
            limits=max(1, min(8, len(os.sched_getaffinity(0)) // 3))
        ):
            codes, mse, info = balanced(data, fit, folder, signature)
    elif arm == "flash":
        from flash_sid.simhash import SimHashTokenizer

        tokenizer = SimHashTokenizer(
            input_dim=data.shape[1], num_codebooks=3, codebook_size=256, seed=42
        )
        codes = tokenizer.encode(data)
        tokenizer.save(folder / "projection.npz")
        mse = None
        info = dict(reconstruction="not_defined_for_binary_hash")
    else:
        codes, mse, info = neural(data, fit, val, folder, signature, arm)
    if codes.shape != (len(data), 3) or codes.min() < 0 or codes.max() >= 256:
        raise ValueError("Invalid codebook shape")
    paths, _ = canonical_paths(codes)
    atomic(folder / "sid.json", paths)
    save_binary(folder / "codes.npz", lambda f: np.savez(f, codes=codes))
    record = dict(
        arm=arm,
        signature=signature,
        embedding_signature=embedding_signature,
        source_commit="0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1",
        sid_sha256=sha(folder / "sid.json"),
        mse=mse,
        shared_reconstruction=additive_reconstruction(data, codes, train),
        items=len(data),
        quantizer_fit_sha256=hashlib.sha256(fit.tobytes()).hexdigest(),
        quantizer_validation_sha256=hashlib.sha256(val.tobytes()).hexdigest(),
        **diagnostics(data, codes, paths),
        **info,
    )
    atomic(folder / "metrics.json", record)
    progress(folder, arm, 1, 1, completed=True)
    (folder / "resume.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=[*ARMS, "gate"])
    args = cli.parse_args()
    if args.arm == "gate":
        publish()
    else:
        train_arm(args.arm)

"""Exact pair-weighted cosines in the original normalized item embedding space."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from cfindex.panel import sha
from prepare import atomic

ARMS = ("balanced", "rqvae", "rqkmeans_plus", "flash")


def pair_totals(x, groups):
    # Dot products of every ordered distinct pair via squared group sums.
    _, ids = np.unique(groups, axis=0, return_inverse=True)
    order = np.argsort(ids, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(ids[order])) + 1]
    sizes = np.diff(np.r_[starts, len(ids)])
    count = int(np.sum(sizes * (sizes - 1)))
    sums = np.add.reduceat(x[order], starts, axis=0, dtype=np.float64)
    sumsq = np.einsum("ij,ij->", sums, sums) - np.einsum(
        "ij,ij->", x, x, dtype=np.float64
    )
    return float(sumsq), count


def additive_reconstruction(x, codes, train):
    """Common diagnostic decoder fit on training items from the three codewords."""
    from scipy.sparse import csr_matrix
    from scipy.linalg import pinvh

    n = len(codes)
    columns = (codes + np.array([0, 256, 512])).ravel()
    design = csr_matrix((np.ones(3 * n), columns, 3 * np.arange(n + 1)), shape=(n, 768))
    fitted_design = design[train]
    # The fixed design has gauge symmetries. The pseudoinverse yields a unique
    # least-squares prediction even when individual codeword vectors are nonunique.
    inverse = pinvh((fitted_design.T @ fitted_design).toarray(), rtol=1e-10)
    decoder = inverse @ (fitted_design.T @ x[train])
    decoded = design @ decoder
    errors = ((decoded - x) ** 2).mean(axis=1)
    heldout = np.ones(n, dtype=bool)
    heldout[train] = False
    return dict(
        fit="linear additive decoder on training-window items only",
        catalog_mse=float(errors.mean()),
        outside_train_mse=float(errors[heldout].mean()) if heldout.any() else None,
    )


def diagnostics(x, codes, paths):
    totals = [
        pair_totals(x, g)
        for g in (codes[:, :2], codes[:, :1], np.zeros((len(x), 1), dtype="int8"))
    ]
    shared, broad, random = totals
    only = (broad[0] - shared[0], broad[1] - shared[1])
    fractions = {
        k: (total / count if count else None)
        for k, (total, count) in zip(
            ("same_l12", "l1_only", "random"), (shared, only, random)
        )
    }
    index = {tuple(p): i for i, p in enumerate(paths)}
    roundtrip = len(index) == len(paths) and all(
        index[tuple(p)] == i for i, p in enumerate(paths)
    )
    groups = Counter(map(tuple, codes))
    return dict(
        active_codes=[len(np.unique(col)) for col in codes.T],
        unique_l12=len(np.unique(codes[:, :2], axis=0)),
        max_collision_bucket=max(groups.values()),
        collision_fraction=(len(paths) - len(groups)) / len(paths),
        cosine=fractions,
        cosine_ordered_pair_counts=dict(
            zip(fractions, (shared[1], only[1], random[1]))
        ),
        roundtrip=roundtrip,
    )


def publish():
    root = Path("work/quant/full")
    metrics = {
        name: json.loads((root / name / "metrics.json").read_text()) for name in ARMS
    }
    for name, record in metrics.items():
        if sha(root / name / "sid.json") != record["sid_sha256"]:
            raise ValueError("SID manifest disagreement")
    if len({r["embedding_signature"] for r in metrics.values()}) != 1:
        raise ValueError("Embedding mismatch")
    by_arm = {}
    for arm, result in metrics.items():
        cosine = result["cosine"]
        checks = dict(
            active=result["active_codes"][0] >= 200,
            l12=result["unique_l12"] >= 3000,
            semantic=all(value is not None for value in cosine.values())
            and cosine["same_l12"] > cosine["l1_only"] > cosine["random"],
            roundtrip=result["roundtrip"],
        )
        by_arm[arm] = dict(passed=all(checks.values()), checks=checks)
    record = dict(
        arms=metrics,
        passed=all(g["passed"] for g in by_arm.values()),
        checks=by_arm,
        main="balanced",
        sft_arms=["balanced", "rqvae"],
    )
    atomic("experiments/upstream-gate.json", record)
    if not record["passed"]:
        raise RuntimeError(f"Prerequisite failed {by_arm}")
    return record

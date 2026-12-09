from itertools import permutations

import numpy as np

from cfindex.gates import additive_reconstruction, diagnostics
from cfindex.panel import category_text


def test_exact_pair_weighted_cosines_and_distinct_paths():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(9, 5)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    codes = np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 2],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 1, 1],
            [2, 3, 2],
            [2, 3, 0],
        ]
    )
    record = diagnostics(x, codes, codes.tolist())
    groups = {"same_l12": [], "l1_only": [], "random": []}
    for i, j in permutations(range(len(x)), 2):
        g = (
            "same_l12"
            if (codes[i, :2] == codes[j, :2]).all()
            else "l1_only"
            if codes[i, 0] == codes[j, 0]
            else None
        )
        v = float(x[i] @ x[j])
        groups["random"].append(v)
        if g:
            groups[g].append(v)
    for g, values in groups.items():
        assert np.isclose(record["cosine"][g], np.mean(values), atol=1e-6)
        assert record["cosine_ordered_pair_counts"][g] == len(values)
    assert record["roundtrip"] and record["unique_l12"] == 5


def test_category_and_train_only_reconstruction():
    assert (
        category_text(dict(main_category="A", categories=["A", ["B", "C"]]))
        == "A > B > C"
    )
    codes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    x = np.array([[0.0], [1.0], [3.0], [11.0]])
    result = additive_reconstruction(x, codes, [0, 1, 2])
    assert np.isclose(result["outside_train_mse"], 49.0)

"""Capacity-constrained Lloyd assignments on training rows, then out-of-sample prediction."""
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist


def balanced_assign(rows, centers):
    distance = cdist(rows, centers, 'sqeuclidean')
    order = np.argsort(distance, axis=1, kind='stable')
    # Fill equal capacities. Resolve competing requests by nearest distance then row index.
    capacities = np.full(len(centers), len(rows) // len(centers))
    capacities[:len(rows) % len(centers)] += 1
    result = np.full(len(rows), -1)
    for rank in range(len(centers)):
        pending = np.flatnonzero(result < 0)
        if not len(pending):
            break
        preferred = order[pending, rank]
        sort = np.lexsort((pending, distance[pending, preferred], preferred))
        ids = pending[sort]
        groups = preferred[sort]
        for chunk in np.split(np.arange(len(ids)), np.flatnonzero(np.diff(groups)) + 1):
            group = groups[chunk[0]]
            accepted = ids[chunk[:capacities[group]]]
            result[accepted] = group
            capacities[group] -= len(accepted)
    if np.any(result < 0) or capacities.any():
        raise RuntimeError("Constrained assignment failed")
    return result


def quantize(embeddings, train, notify, k=256):
    rng = np.random.default_rng(42)
    pca = PCA(n_components=32, svd_solver='randomized', random_state=42).fit(embeddings[train])
    latent = pca.transform(embeddings)
    residual = latent.copy()
    all_codes = []
    books = []
    for level in range(3):
        rows = residual[train]
        centers = rows[rng.choice(len(rows), k, replace=False)].copy()
        previous = None
        for iteration in range(30):
            assignments = balanced_assign(rows, centers)
            notify(level * 30 + iteration + 1, 90)
            if previous is not None and np.array_equal(previous, assignments):
                break
            centers = np.stack([rows[assignments == i].mean(0) for i in range(k)])
            previous = assignments
        ids = np.concatenate([cdist(block, centers, 'sqeuclidean').argmin(1)
                              for block in np.array_split(residual, max(1, len(residual)//2048))])
        ids[train] = assignments
        books.append(centers)
        all_codes.append(ids)
        residual -= centers[ids]
    decoded = pca.inverse_transform(latent - residual)
    return np.stack(all_codes, axis=1), float(np.mean(np.square(decoded - embeddings))), dict(
        books=np.stack(books), components=pca.components_, mean=pca.mean_)

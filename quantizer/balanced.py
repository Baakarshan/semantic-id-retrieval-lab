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


def quantize(embeddings, train, notify, k=256, validation=None, max_iterations=2000):
    rng = np.random.default_rng(42)
    pca = PCA(n_components=32, svd_solver='randomized', random_state=42).fit(embeddings[train])
    latent = pca.transform(embeddings)
    residual = latent.copy()
    all_codes = []
    books = []
    iterations, selected, val_errors = [], [], []
    used = 0
    for level in range(3):
        rows = residual[train]
        centers = rows[rng.choice(len(rows), k, replace=False)].copy()
        previous = None
        best = float('inf')
        chosen = None
        # Reserve at least one Lloyd update for each subsequent codebook.
        for iteration in range(1, max_iterations-used-(2-level)+1):
            assignments = balanced_assign(rows, centers)
            centers = np.stack([rows[assignments == i].mean(0) for i in range(k)])
            quality = (float(cdist(residual[validation], centers, 'sqeuclidean').min(1).mean()/rows.shape[1])
                       if validation is not None else float(np.square(rows-centers[assignments]).mean()))
            if quality < best * (1-1e-5):
                best = quality
                chosen = (centers.copy(), assignments.copy(), iteration)
            notify(used+iteration, max_iterations)
            converged = previous is not None and np.array_equal(previous, assignments)
            if converged or iteration-chosen[2] >= 10:
                break
            previous = assignments
        used += iteration
        iterations.append(iteration)
        centers, assignments, selected_iteration = chosen
        selected.append(selected_iteration)
        val_errors.append(best)
        ids = np.concatenate([cdist(block, centers, 'sqeuclidean').argmin(1)
                              for block in np.array_split(residual, max(1, len(residual)//2048))])
        ids[train] = assignments
        books.append(centers)
        all_codes.append(ids)
        residual -= centers[ids]
    decoded = pca.inverse_transform(latent - residual)
    return np.stack(all_codes, axis=1), float(np.mean(np.square(decoded - embeddings))), dict(
        books=np.stack(books), components=pca.components_, mean=pca.mean_,
        iterations=np.asarray(iterations), best_iterations=np.asarray(selected), validation_mse=np.asarray(val_errors))

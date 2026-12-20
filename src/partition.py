"""Max-p-Cut local search and weighted partition statistics"""

from __future__ import annotations

import numpy as np


def _adjacency(A) -> np.ndarray:
    matrix = np.asarray(A, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A must be a square adjacency matrix.")

    if not np.allclose(matrix, matrix.T) or np.any(np.diag(matrix)):
        raise ValueError("A must be symmetric with a zero diagonal.")

    return matrix


def _labels(labels, n: int) -> np.ndarray:
    values = np.asarray(labels)

    if values.shape != (n,) or not np.issubdtype(values.dtype, np.integer):
        if n == 0 and values.shape == (0,):
            return values.astype(int)

        raise ValueError("labels must contain one integer group per node.")

    return values


def _weights(labels: np.ndarray, A: np.ndarray) -> tuple[float, float]:
    internal = float(
        np.triu(A * (labels[:, None] == labels[None, :]), 1).sum()
    )

    return float(np.triu(A, 1).sum()) - internal, internal


def partition_weights(labels, A) -> tuple[float, float]:
    """Return cut and internal weights, counting each undirected edge once"""

    matrix = _adjacency(A)

    return _weights(_labels(labels, len(matrix)), matrix)


def max_p_cut_local_search(
    A,

    p          : int,
    n_restarts : int = 20  ,
    max_iter   : int = 2000,
    seed       : int = 42  ,
) -> tuple[np.ndarray, float, float]:
    """Maximize between-group edge weight by seeded multistart local search"""

    matrix = _adjacency(A)

    n = len(matrix)
    if n == 0:
        return np.empty(0, dtype=int), 0.0, 0.0

    p = min(int(p), n)

    rng = np.random.default_rng(seed)

    best_labels   =  np.zeros(n, dtype=int)
    best_cut      = -np.inf
    best_internal =  np.inf

    for _ in range(max(1, int(n_restarts))):
        labels = rng.integers(0, p, size=n)

        labels[rng.permutation(n)[:p]] = np.arange(p)

        sums = np.column_stack(
            [
                matrix[:, labels == g].sum(axis=1)
                for g in range(p)
            ]
        )

        for _ in range(max(1, int(max_iter))):
            improved = False

            for node in rng.permutation(n):
                old   = labels[node]
                gains = sums  [node, old] - sums[node]

                gains[old] = -np.inf

                new = int(np.argmax(gains))
                if gains[new] > 1e-12:
                    labels[node] = new
                    sums[:, old] -= matrix[:, node]
                    sums[:, new] += matrix[:, node]

                    improved = True

            if not improved:
                break

        cut, internal = _weights(labels, matrix)

        if cut > best_cut + 1e-12:
            best_labels   = labels.copy()
            best_cut      = cut
            best_internal = internal

    return best_labels, best_cut, best_internal


def active_max_p_cut(
    adjacency: np.ndarray,
    p        : int       ,

    *,

    n_restarts: int = 40  ,
    max_iter  : int = 2000,
    seed      : int = 42  ,
) -> tuple[np.ndarray, float]:
    """Partition nonisolated facilities and return labels (-1 for isolates) and cut share"""

    nodes  = np.flatnonzero(    adjacency.any(axis=1))
    labels = np.full       (len(adjacency), -1       )

    if not nodes.size:
        return labels, 0.0

    labels[nodes], cut, internal = max_p_cut_local_search(
        adjacency[np.ix_(nodes, nodes)],
        p                              ,

        n_restarts=min(n_restarts, max(5, 2400 // len(nodes))),
        max_iter  =min(max_iter  , 800                       ) if len(nodes) > 400 else max_iter,

        seed=seed,
    )

    return labels, cut / (cut + internal)


def partition_densities(labels, A) -> tuple[float, float]:
    """Return mean edge weights per possible pair within and between groups"""

    matrix = _adjacency(A)
    groups = _labels   (labels, len(matrix))

    sizes = np.bincount(groups)

    internal_pairs = float(np.sum (sizes * (sizes - 1) / 2))
    external_pairs = len  (groups) * (len(groups) - 1) / 2 - internal_pairs

    cut, internal = _weights(groups, matrix)

    return (
        internal / internal_pairs if internal_pairs else 0.0,
        cut      / external_pairs if external_pairs else 0.0,
    )


def cluster_delta_stats(labels, A, p: int) -> list[dict]:
    """Return size, mean internal/external strength and their ratio per group"""

    matrix = _adjacency(A)
    groups = _labels   (labels, len(matrix))

    if int(p) != p or p < 1 or np.any(groups >= p):
        raise ValueError("p must be positive and include every group label.")

    rows = []
    for group in range(int(p)):
        members = np.flatnonzero(groups == group)

        size = len(members)

        delta_in  = float(matrix[np.ix_(members, members        )].sum() / size) if size else 0.0
        delta_out = float(matrix[np.ix_(members, groups != group)].sum() / size) if size else 0.0

        rows.append({
            "cluster"   : group    ,
            "size"      : size     ,
            "delta_in"  : delta_in ,
            "delta_out" : delta_out,
            "score"     : delta_out / (delta_in + 1e-9),
        })

    return rows

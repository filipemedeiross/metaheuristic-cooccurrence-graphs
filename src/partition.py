"""Max-p-Cut local search and weighted partition statistics"""

from __future__ import annotations

import numpy as np


def _adjacency(A) -> np.ndarray:
    matrix = np.asarray(A, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A must be a square adjacency matrix.")

    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("A must contain finite, nonnegative weights.")

    if not np.allclose(matrix, matrix.T) or np.any(np.diag(matrix)):
        raise ValueError("A must be symmetric with a zero diagonal.")

    return matrix


def _labels(labels, n: int) -> np.ndarray:
    values = np.asarray(labels)

    if values.shape != (n,) or not np.issubdtype(values.dtype, np.integer):
        if n == 0 and values.shape == (0,):
            return values.astype(int)

        raise ValueError("labels must contain one integer group per node.")

    if np.any(values < 0):
        raise ValueError("Group labels must be nonnegative.")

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

    if int(p) != p or p < 1:
        raise ValueError("p must be a positive integer.")

    n = len(matrix)
    if n == 0:
        return np.empty(0, dtype=int), 0.0, 0.0

    p = min(int(p), n)

    rng = np.random.default_rng(seed)

    best_labels   = np.zeros(n, dtype=int)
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
            best_labels, best_cut, best_internal = labels.copy(), cut, internal

    return best_labels, best_cut, best_internal


def _densities(labels, A) -> tuple[float, float]:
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


def internal_density(labels, A) -> float:
    """Mean edge weight across all possible pairs within groups"""

    return _densities(labels, A)[0]


def external_density(labels, A) -> float:
    """Mean edge weight across all possible pairs between groups"""

    return _densities(labels, A)[1]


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

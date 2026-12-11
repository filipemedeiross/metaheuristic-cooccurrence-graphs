"""Read and perturb weighted graphs in the p-median solver input format"""

from pathlib import Path

import numpy as np


def read_instance_edges(path: Path) -> tuple[int, int, int, dict[tuple[int, int], int]]:
    """Read n, m, p and the undirected edges with zero-based indices"""

    with path.open() as file:
        n, m, p = map(int, file.readline().split())

        edges = {}
        count = 0
        for count, fields in enumerate(
            (line.split() for line in file if line.strip()), 1
        ):
            u, v, weight = map(int, fields)

            edges[min(u, v) - 1, max(u, v) - 1] = weight

        if count != m:
            raise ValueError(f"Expected {m} edges in {path.name}, found {count}.")

    return n, m, p, edges


def shortest_path_distances(
    n    : int ,
    edges: dict[tuple[int, int], int],
    path : Path,
) -> np.ndarray:
    """Compute all-pairs shortest paths for a connected graph"""

    distances = np.full((n, n), np.inf)
    for (u, v), weight in edges.items():
        distances[u, v] = distances[v, u] = weight

    np.fill_diagonal(distances, 0)

    for k in range(n):
        np.minimum(distances, distances[:, k, None] + distances[k, :], out=distances)

    if not np.isfinite(distances).all():
        raise ValueError(f"Disconnected graph in {path.name}.")

    return distances


def load_perturbed_distances(
    path: Path,

    *,

    delta            : float,
    seed             : int  ,
    affected_fraction: float = 0.10,
) -> np.ndarray:
    """Perturb a seeded sample of undirected edge costs before computing distances"""

    if not np.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative.")

    if not 0 <= affected_fraction <= 1:
        raise ValueError("affected_fraction must be between 0 and 1.")

    n, _, _, edges = read_instance_edges(path)

    ordered_edges = sorted(
        (
            edge
            for edge in edges
            if  edge[0] != edge[1]
        ),

        key=lambda edge: edge[0],
    )

    if ordered_edges and affected_fraction and delta:
        rng = np.random.default_rng(seed)

        count = max(1, round(len(ordered_edges) * affected_fraction))

        selected = np.sort(rng.choice(len(ordered_edges), size=count, replace=False))

        for index in selected:
            edge = ordered_edges[index]

            multiplier = 1.0 + float(rng.uniform(-delta, delta))

            edges[edge] = max(1, round(edges[edge] * multiplier))

    return shortest_path_distances(n, edges, path)

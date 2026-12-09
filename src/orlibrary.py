"""OR-Library p-median instances and optional xopt k-medoids starts"""

import re

from pathlib        import Path
from importlib.util import find_spec
from dataclasses    import dataclass

import numpy as np


@dataclass
class PmedianInstance:
    n: int
    m: int
    p: int

    distances         : np.ndarray
    initial_facilities: list[int] | None


def _read_instance_edges(
    path: Path,
) -> tuple[int, int, int, dict[tuple[int, int], int]]:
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


def _shortest_path_distances(
    n    : int ,
    edges: dict[tuple[int, int], int],
    path : Path,
) -> np.ndarray:
    distances = np.full((n, n), np.inf)

    for (u, v), weight in edges.items():
        distances[u, v] = distances[v, u] = weight

    np.fill_diagonal(distances, 0)

    for k in range(n):
        np.minimum(distances, distances[:, k, None] + distances[k, :], out=distances)

    if not np.isfinite(distances).all():
        raise ValueError(f"Disconnected graph in {path.name}.")

    return distances


def select_instances(
    directory: Path,

    pattern: str | None = None,
    limit  : int | None = None,
) -> list[Path]:
    """Filter instance filenames by regular expression, then limit in numeric order"""

    regex = re.compile(pattern or "")

    def order(path: Path) -> tuple[float, str]:
        suffix = re.search(r"(\d+)$", path.stem)

        return (int(suffix[1]) if suffix else float("inf"), path.name)

    paths = (
        path
        for path in directory.glob("pmed*.txt")
        if  path.is_file() and path.name != "pmedopt.txt" and regex.search(path.name)
    )

    return sorted(paths, key=order)[:limit]


def load_best_known_costs(path: Path) -> dict[str, int]:
    """Read published objective values keyed by instance filename"""

    with path.open() as file:
        next(file)

        rows = (
            line.split()
            for line in file
            if  line.strip()
        )

        return {
            f"{name}.txt" : int(cost)
            for name, cost in rows
        }


def load_perturbed_distances(
    path: Path,

    *,

    delta            : float,
    seed             : int  ,
    affected_fraction: float = 0.10,
) -> np.ndarray:
    """Perturb a seeded sample of undirected edge costs before computing distances"""

    if not np.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative."     )

    if not 0 <= affected_fraction <= 1:
        raise ValueError("affected_fraction must be between 0 and 1.")

    n, _, _, edges = _read_instance_edges(path)

    ordered_edges  = sorted(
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

        selected = np.sort(
            rng.choice(
                len(ordered_edges),

                size   =count,
                replace=False,
            )
        )

        for index in selected:
            edge       = ordered_edges[index]
            multiplier = 1.0 + float(rng.uniform(-delta, delta))

            edges[edge] = max(1, round(edges[edge] * multiplier))

    return _shortest_path_distances(n, edges, path)


def load_instance(path: Path, *, warm_start: bool = True) -> PmedianInstance:
    """Compute shortest paths and optionally obtain zero-based initial facilities"""

    n, m, p, edges = _read_instance_edges    (path)
    distances      = _shortest_path_distances(n, edges, path)

    facilities = None

    if warm_start and find_spec("xopt") is not None:
        import xopt

        instance   = xopt.Instance(str(path))
        facilities = xopt.kmedoids(instance , max_iter=5, restarts=5)[0].medoids

    return PmedianInstance(n, m, p, distances, facilities)

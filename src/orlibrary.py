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


def load_instance(path: Path, *, warm_start: bool = True) -> PmedianInstance:
    """Compute shortest paths and optionally obtain zero-based initial facilities"""

    with path.open() as file:
        n, m, p = map(int, file.readline().split())

        distances = np.full((n, n), np.inf)
        edges     = (
            line.split()
            for line in file
            if  line.strip()
        )

        count = 0

        for count, fields in enumerate(edges, 1):
            u, v, weight = map(int, fields)

            distances[u - 1, v - 1] = distances[v - 1, u - 1] = weight

        if count != m:
            raise ValueError(f"Expected {m} edges in {path.name}, found {count}.")

    np.fill_diagonal(distances, 0)

    for k in range(n):
        np.minimum(distances, distances[:, k, None] + distances[k, :], out=distances)

    if not np.isfinite(distances).all():
        raise ValueError(f"Disconnected graph in {path.name}.")

    facilities = None

    if warm_start and find_spec("xopt") is not None:
        import xopt

        instance   = xopt.Instance(str(path))
        facilities = xopt.kmedoids(instance , max_iter=5, restarts=5)[0].medoids

    return PmedianInstance(n, m, p, distances, facilities)

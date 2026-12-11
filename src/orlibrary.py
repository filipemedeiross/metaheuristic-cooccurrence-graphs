"""OR-Library p-median instances and optional xopt k-medoids starts"""

import re

from pathlib        import Path
from importlib.util import find_spec
from dataclasses    import dataclass

import numpy as np

from .pmedian_graph import (
    load_perturbed_distances as load_perturbed_distances,
    read_instance_edges    ,
    shortest_path_distances,
)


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

    n, m, p, edges = read_instance_edges    (          path)
    distances      = shortest_path_distances(n, edges, path)

    facilities = None

    if warm_start and find_spec("xopt") is not None:
        import xopt

        instance   = xopt.Instance(str(path))
        facilities = xopt.kmedoids(instance , max_iter=5, restarts=5)[0].medoids

    return PmedianInstance(n, m, p, distances, facilities)

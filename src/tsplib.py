"""Geometric TSPLIB95 instances and their conversion to p-median graphs"""

import re
import csv

from pathlib         import Path
from itertools       import chain
from typing          import TextIO
from collections.abc import Iterator
from contextlib      import contextmanager
from tempfile        import TemporaryDirectory

import numpy as np


GEOMETRIC_TYPES = {"EUC_2D", "CEIL_2D", "ATT", "GEO"}


def _read_header(file: TextIO) -> tuple[dict[str, str], str]:
    fields = {}

    for raw_line in file:
        line = raw_line.strip().upper()

        if line == "EOF" or line.endswith("_SECTION"):
            return fields, line

        parts = line.replace(":", " ", 1).split(maxsplit=1)

        if len(parts) == 2:
            key, value  = parts
            fields[key] = value

    return fields, ""


def _find_coordinates(file: TextIO, first_section: str) -> bool:
    for line in chain((first_section,), file):
        marker = line.strip().upper()

        if marker == "NODE_COORD_SECTION":
            return True
        if marker == "EOF":
            break

    return False


def select_geometric_instances(
    directory: Path,

    *,

    max_dimension   : int,
    pattern         : str | None = None,
    limit           : int | None = None,
    edge_weight_type: str | None = None,
) -> list[Path]:
    """Filter local TSPs by header and sort by dimension and filename"""

    regex = re.compile(pattern or "")

    kinds = (
        GEOMETRIC_TYPES
        if   edge_weight_type is None
        else GEOMETRIC_TYPES & {edge_weight_type}
    )

    instances = []
    for path in directory.glob("*.tsp"):
        if not path.is_file() or not regex.search(path.name):
            continue

        with path.open(encoding="latin-1") as file:
            header, first_section = _read_header(file)

            if header.get("TYPE") != "TSP" or header.get("EDGE_WEIGHT_TYPE") not in kinds:
                continue

            n = int(header.get("DIMENSION", "0"))
            if 0 < n <= max_dimension and _find_coordinates(file, first_section):
                instances.append((n, path.name, path))

    return [path for _, _, path in sorted(instances)[:limit]]


def geographic_benchmark_instances(root: Path) -> list[Path]:
    """Local GEO instances represented in both TSPLIB benchmarks"""

    paths = select_geometric_instances(
        root / "instances" / "tsplib",

        max_dimension   =300  ,
        edge_weight_type="GEO",
    )

    for benchmark in (
        "tsplib_reopt_facility_removal",
        "tsplib_max_k_cut_variants"    ,
    ):
        with (root / "results" / f"{benchmark}_raw.csv").open(encoding="utf-8") as file:
            names = {
                row["instance"]
                for row in csv.DictReader(file)
            }

        paths = [
            path
            for path      in paths
            if  path.stem in names
        ]

    return paths


def load_geometric_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return plot coordinates and direct TSPLIB weights in node ID order"""

    with path.open(encoding="latin-1") as file:
        header, first_section = _read_header(file)

        kind = header.get("EDGE_WEIGHT_TYPE")
        if header.get("TYPE") != "TSP" or kind not in GEOMETRIC_TYPES:
            raise ValueError(f"Unsupported geometric TSP in {path.name}.")

        if not _find_coordinates(file, first_section):
            raise ValueError(f"Missing NODE_COORD_SECTION in {path.name}.")

        n      = int(header["DIMENSION"])
        points = {}

        for raw_line in file:
            line   = raw_line.strip()
            marker = line    .upper()

            if marker == "EOF" or marker.endswith("_SECTION"):
                break

            if line:
                node, x, y = line.split()

                node_id = int(node)
                if node_id in points:
                    raise ValueError(f"Duplicate node {node_id} in {path.name}.")

                points[node_id] = (float(x), float(y))

    if n < 1 or points.keys() != set(range(1, n + 1)):
        raise ValueError(f"Expected coordinates for nodes 1 through {n} in {path.name}.")

    coords = np.asarray([points[node] for node in range(1, n + 1)])
    if not np.isfinite(coords).all():
        raise ValueError(f"Nonfinite coordinates in {path.name}.")

    if kind == "GEO":
        degrees = np.trunc(coords)

        decimal_degrees = degrees + (coords - degrees) * 5 / 3
        lat, lon        = (3.141592 / 180 * decimal_degrees).T
        coords          = decimal_degrees[:, ::-1]

        q1 = np.cos(lon[:, None] - lon)
        q2 = np.cos(lat[:, None] - lat)
        q3 = np.cos(lat[:, None] + lat)

        cosine  = ((1 + q1) * q2 - (1 - q1) * q3) / 2
        weights = 6378.388 * np.arccos(np.clip(cosine, -1, 1)) + 1
    else:
        x, y = coords.T

        dx = x[:, None] - x
        dy = y[:, None] - y

        if kind == "ATT":
            weights = np.ceil(np.sqrt((dx**2 + dy**2) / 10))
        else:
            euclidean = np.hypot(dx, dy   )
            weights   = np.ceil (euclidean) if kind == "CEIL_2D" else euclidean + 0.5

    weights = weights.astype(np.int64)

    np.fill_diagonal(weights, 0)

    return coords, weights


def load_edge_weights(path: Path) -> np.ndarray:
    """Compute symmetric integer TSPLIB weights in node ID order"""

    return load_geometric_data(path)[1]


@contextmanager
def pmedian_solver_input(
    path: Path, p: int = 5, *, weights: np.ndarray | None = None
) -> Iterator[Path]:
    """Write a temporary complete graph in the format expected by pymedian"""

    if weights is None:
        weights = load_edge_weights(path)

    n = len(weights)

    with TemporaryDirectory(prefix="tsplib-") as temporary:
        target = Path(temporary) / f"{path.stem}.txt"

        with target.open("w", encoding="ascii") as file:
            file.write     (f"{n} {n * (n - 1) // 2} {p}\n")
            file.writelines(
                f"{i + 1} {j + 1} {weights[i, j]}\n"
                for i in range(n)
                for j in range(i + 1, n)
            )

        yield target

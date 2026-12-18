"""Minimum number of elite Voronoi partitions covering a p-median memory"""

import highspy

import numpy    as np
import networkx as nx

from numpy.typing  import ArrayLike

from .cooccurrence import EliteMemory


def _has_perfect_matching(nearest: np.ndarray) -> bool:
    """Match each selected facility to a distinct nearest reference median"""

    p                   = len       (nearest)
    facilities, regions = np.nonzero(nearest)

    graph = nx.Graph(
        zip(facilities, regions + p)
    )

    matching = nx.bipartite.maximum_matching(
        graph,

        top_nodes=range(p),
    )

    return len(matching) == 2 * p


def voronoi_coverage(
    elite    : EliteMemory | ArrayLike,
    distances:               ArrayLike,
) -> np.ndarray:
    """Entry [i, j] says whether solution j can occupy every region of i once"""

    matrix    = np.asarray(
        elite.matrix
        if   isinstance(elite, EliteMemory)
        else            elite
    )
    distances = np.asarray(distances)

    if (
                    matrix.ndim != 2      or
        not         matrix.size           or
        not np.isin(matrix, (0, 1)).all()
    ):
        raise ValueError("Expected a nonempty binary elite matrix.")

    m, n = matrix.shape

    if (
                        distances .shape != (n, n) or
        not np.isfinite(distances).all()
    ):
        raise ValueError("Expected finite distances between all candidate facilities.")

    sizes = np.count_nonzero(matrix, axis=1)

    if (
        not           sizes[0]        or
        not (sizes == sizes[0]).all()
    ):
        raise ValueError("All solutions must select the same positive number of facilities.")

    solutions = np.nonzero(matrix            )[1].reshape(m, -1)
    coverage  = np.empty  ((m, m), dtype=bool)

    for i, reference in enumerate(solutions):
        costs = distances[:, reference]

        nearest = (
            costs == costs.min(axis=1, keepdims=True)
        )[solutions]

        coverage[i] = nearest.any(axis=1     )  .all(axis=1   )
        ties        = nearest.sum(axis=(1, 2)) > len(reference)

        for j in np.flatnonzero(coverage[i] & ties):
            coverage[i, j] = _has_perfect_matching(nearest[j])

    return coverage


def minimum_cover(coverage: np.ndarray) -> np.ndarray:
    """Return a smallest set of row indices covering every column"""

    full = np.flatnonzero(coverage.all(axis=1))
    if full.size:
        return full[:1]

    model = highspy.Highs()

    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads"    , 1    )
    model.setOptionValue("mip_rel_gap", 0.0  )

    selected = model.addBinaries(len(coverage), obj=1.0)

    for column in coverage.T:
        model.addConstr(
            model.qsum(selected[np.flatnonzero(column)]) >= 1
        )

    model.run()

    if model.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError("HiGHS did not prove an optimal Voronoi cover.")

    return np.flatnonzero(np.asarray(model.getSolution().col_value) > 0.5)


def count_voronoi_patterns(
    elite    : EliteMemory | ArrayLike,
    distances:               ArrayLike,
) -> int:
    """Return K*, the number of partitions (WORK if 1, NOT WORK otherwise)"""

    return len(minimum_cover(voronoi_coverage(elite, distances)))

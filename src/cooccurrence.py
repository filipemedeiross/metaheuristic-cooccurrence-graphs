"""
Co-occurrence analysis of binary facility selections in solution memories.

Graphs retain all facilities, including those absent from the selected memory.
"""

from typing          import Any
from dataclasses     import dataclass
from collections.abc import Iterable , Mapping, Sequence

import numpy    as np
import networkx as nx

from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class EliteMemory:
    """Cost-ordered binary solution matrix and corresponding objective values"""

    matrix: NDArray[np.int64  ]
    costs : NDArray[np.float64]

    @property
    def cutoff(self) -> float:
        return float(self.costs[-1])


def select_elite_memory(
    memory: Sequence[Mapping[str, Any]], fraction: float = 0.05
) -> EliteMemory:
    """Keep ceil(fraction * solutions) cheapest entries, including at least one"""

    if not memory:
        raise ValueError("Long-term memory is empty.")

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")

    count = int(np.ceil(len(memory) * fraction))

    selected = sorted    (memory, key=lambda solution: solution["cost"])[:count]
    matrix   = np.asarray(
        [
            solution["facilities"]
            for solution in selected
        ]
    )

    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("Facilities must be nonempty binary vectors of equal length.")

    if not np.isin(matrix, (0, 1)).all():
        raise ValueError("Facilities must use binary encoding.")

    costs = np.asarray([solution["cost"] for solution in selected], dtype=float)

    if not np.isfinite(costs).all():
        raise ValueError("Solution costs must be finite.")

    return EliteMemory(matrix.astype(np.int64), costs)


def cooccurrence_matrix(matrix: ArrayLike | EliteMemory) -> NDArray[np.int64]:
    """Count joint selections, reusing validated int64 matrices from EliteMemory"""

    if isinstance(matrix, EliteMemory):
        selections = matrix.matrix
    else:
        selections = np.asarray(matrix)

        if selections.ndim != 2 or not np.isin(selections, (0, 1)).all():
            raise ValueError("matrix must be a two-dimensional binary selection matrix.")

        selections = selections.astype(np.int64)

    adjacency = selections.T @ selections

    np.fill_diagonal(adjacency, 0)

    return adjacency


def build_cooccurrence_graph(adjacency: ArrayLike) -> nx.Graph:
    """Build an undirected weighted graph, retaining isolated facilities"""

    return nx.from_numpy_array(np.asarray(adjacency))


def detect_communities(graph: nx.Graph) -> list[frozenset[int]]:
    """Find greedy modularity communities using topology, as in the source notebook"""

    if graph.number_of_edges() == 0:
        return [frozenset((node,)) for node in graph]

    return list(
        nx.community.greedy_modularity_communities(graph, weight=None)
    )


def community_rows(
    graph           : nx.Graph               ,
    communities     : Iterable[Iterable[int]],
    best_facilities : Iterable[int] = (),
) -> list[dict[str, Any]]:
    """Summarize non-singleton communities and positive internal edge weights"""

    best = set(best_facilities)
    rows = []

    for index, community in enumerate(communities):
        members = set(community)

        if len(members) <= 1:
            continue

        weights = [
            data["weight"]
            for *_, data in graph.subgraph(members).edges(data=True)
        ]

        rows.append({
            "community" : index,

            "size"            : len   (members),
            "facilities"      : sorted(members),
            "best_facilities" : sorted(members & best),

            "mean_cooccurrence" : float(np.mean(weights)) if weights else 0.0,
        })

    return rows


def facility_metrics(graph: nx.Graph) -> dict[str, NDArray]:
    """Compute k-core, strength and the original weighted betweenness definition"""

    cores       = nx.core_number           (graph)
    betweenness = nx.betweenness_centrality(graph, weight="weight")

    return {
        "k_core"      : np.asarray([cores       [node]                  for node in graph], dtype=int),
        "strength"    : np.asarray([graph.degree(node, weight="weight") for node in graph]),
        "betweenness" : np.asarray([betweenness [node]                  for node in graph]),
    }


def ranking_rows(
    values: ArrayLike, best_facilities: Iterable[int] = (), limit: int = 15
) -> list[dict[str, Any]]:
    """Rank facility scores in descending order and mark the best solution"""

    values = np.asarray(values)
    best   = set       (best_facilities)

    return [
        {
            "rank"             : rank     ,
            "facility"         : int(node),
            "score"            : float(values[node]),
            "in_best_solution" : int(node) in best  ,
        }
        for rank, node in enumerate(np.argsort(values)[::-1][:limit], 1)
    ]


def find_cliques_greedy(
    adjacency_matrix: ArrayLike, min_cooccurrence: int = 100
) -> list[list[int]]:
    """Grow cliques with pair counts above a threshold; this is not exhaustive"""

    if min_cooccurrence < 1:
        raise ValueError("min_cooccurrence must be positive.")

    adjacency = np.asarray(adjacency_matrix)

    cliques = []
    used    = set()

    for start in np.argsort((adjacency > 0).sum(axis=1))[::-1]:
        if start in used:
            continue

        clique = {int(start)}

        for candidate in range(len(adjacency)):
            if candidate != start and all(
                adjacency[candidate, node] >= min_cooccurrence
                for node in clique
            ):
                clique.add(candidate)

        if len(clique) >= 3:
            cliques.append(sorted(clique))
            used   .update(       clique )

    return cliques


def clique_solution_stats(
    matrix : ArrayLike,
    costs  : ArrayLike,
    clique : Sequence[int],
) -> tuple[int, float, float]:
    """Return count, mean and minimum cost for solutions containing the clique"""

    if not len(clique):
        return 0, float("nan"), float("nan")

    subset = np.asarray(costs)[
        (np.asarray(matrix)[:, sorted(clique)] == 1).all(axis=1)
    ]

    if not subset.size:
        return 0, float("nan"), float("nan")

    return int(subset.size), float(subset.mean()), float(subset.min())


def clique_rows(
    adjacency       : ArrayLike,
    matrix          : ArrayLike,
    costs           : ArrayLike,
    cliques         : Iterable[Sequence[int]],
    best_facilities : Iterable[int] = ()     ,
) -> list[dict[str, Any]]:
    """Summarize clique pair weights, joint support and solution costs"""

    adjacency = np.asarray(adjacency)
    best      = set       (best_facilities)

    rows = []
    for index, clique in enumerate(cliques, 1):
        count, mean_cost, min_cost = clique_solution_stats(matrix, costs, clique)

        submatrix    = adjacency[np.ix_         (clique, clique)]
        pair_weights = submatrix[np.triu_indices(len(clique), 1)]

        rows.append({
            "clique" : index,

            "size"            : len   (clique),
            "facilities"      : list  (clique),
            "best_facilities" : sorted(set(clique) & best),

            "solutions"         : count,
            "mean_cooccurrence" : float(pair_weights.mean()) if pair_weights.size else 0.0,

            "mean_cost" : mean_cost,
            "min_cost"  : min_cost ,
        })

    return rows


def densest_subgraph_greedy(
    adjacency_matrix: ArrayLike, min_size: int = 3
) -> tuple[set[int], float]:
    """Peel minimum weighted-degree nodes, maximizing internal weight / nodes"""

    if min_size < 1:
        raise ValueError("min_size must be positive.")

    adjacency = np.asarray(adjacency_matrix, dtype=float)
    remaining = np.ones   (len(adjacency)  , dtype=bool )

    degrees = adjacency.sum(axis=1)

    total_weight = float(degrees.sum() / 2)
    best_nodes   = set  ()
    best_density = 0.0

    for size in range(len(adjacency), min_size - 1, -1):
        density = total_weight / size

        if density > best_density:
            best_nodes   = set(np.flatnonzero(remaining).tolist())
            best_density = density

        node = int(
            np.argmin(np.where(remaining, degrees, np.inf))
        )

        total_weight -= degrees  [   node]
        remaining[node] = False
        degrees      -= adjacency[:, node]

    return best_nodes, best_density

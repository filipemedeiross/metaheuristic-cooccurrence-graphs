"""Structural interpretability metrics for weighted co-occurrence graphs"""

from math        import comb
from dataclasses import dataclass
from typing      import TypedDict
from itertools   import combinations

import numpy    as np
import networkx as nx

from .partition    import max_p_cut_local_search
from .cooccurrence import densest_subgraph_greedy, detect_communities


class StructuralMetrics(TypedDict):
    communities_count                      : int
    communities_weighted_modularity        : float
    communities_coverage                   : float
    communities_best_facility_concentration: float
    communities_best_facility_purity       : float

    max_p_cut_fraction_cut            : float
    max_p_cut_best_facility_separation: float

    k_core_max_level          : int
    k_core_core_size          : int
    k_core_core_mass          : float
    k_core_best_core_recall   : float
    k_core_best_core_precision: float

    densest_subgraph_size                            : int
    densest_subgraph_average_internal_weighted_degree: float
    densest_subgraph_edge_percentage                 : float
    densest_subgraph_best_overlap                    : float
    k_core_densest_subgraph_iou                      : float


@dataclass
class GraphStructure:
    metrics: StructuralMetrics

    communities : list[frozenset[int]]
    cut_labels  : np.ndarray
    core_numbers: dict[int, int]

    core : set[int]
    dense: set[int]


def _community_metrics(
    adjacency      : np.ndarray,
    graph          : nx.Graph  ,
    best_facilities: set[int]  ,
    total_weight   : float,

    communities: list[frozenset[int]],
) -> dict[str, int | float]:
    if total_weight:
        modularity = nx.community.modularity(
            graph      ,
            communities,

            weight="weight",
        )

        internal_weight = 0

        for community in communities:
            if len(community) > 1:
                nodes = list(community)

                internal_weight += adjacency[np.ix_(nodes, nodes)].sum()

        coverage = float(internal_weight / (2 * total_weight))
    else:
        modularity = coverage = 0.0

    best_size = len(best_facilities)

    overlaps = [
        len(best_facilities & community)
        for community in communities
    ]
    eligible = [
        overlap
        for community, overlap in zip(communities, overlaps)
        if  len(community) > 1
    ]

    return {
        "communities_count"               : len  (communities),
        "communities_weighted_modularity" : float(modularity ),
        "communities_coverage"            : coverage,

        "communities_best_facility_concentration" : (sum((overlap / best_size) ** 2   for overlap in overlaps) if best_size else 0.0),
        "communities_best_facility_purity"        : (sum( overlap > 0 for overlap in eligible) / len(eligible) if eligible  else 0.0),
    }


def _cut_metrics(
    adjacency      : np.ndarray,
    best_facilities: set[int]  ,

    p           : int  ,
    total_weight: float,
    cut_restarts: int  ,
    cut_max_iter: int  ,
    seed        : int  ,
) -> tuple[np.ndarray, dict[str, float]]:
    p = max(1, min(p, len(adjacency)))

    if total_weight:
        labels, cut_weight, internal_weight = max_p_cut_local_search(
            adjacency,
            p        ,

            n_restarts=cut_restarts,
            max_iter  =cut_max_iter,
            seed      =seed        ,
        )

        fraction_cut = cut_weight / (cut_weight + internal_weight)
    else:
        labels       = np.arange(len(adjacency)) % p
        fraction_cut = 0.0

    pairs = comb(len(best_facilities), 2)

    separated = sum(
        1
        for u, v in combinations(best_facilities, 2)
        if  labels[u] != labels[v]
    )

    return labels, {
        "max_p_cut_fraction_cut"             : fraction_cut,
        "max_p_cut_best_facility_separation" : separated / pairs if pairs else 1.0,
    }


def analyze_structure(
    adjacency      : np.ndarray,
    graph          : nx.Graph  ,
    best_facilities: set[int]  ,
    p              : int,

    *,

    cut_restarts: int = 10  ,
    cut_max_iter: int = 1000,
    seed        : int = 42  ,
) -> GraphStructure:
    """Measure structural patterns and their overlap with the best solution"""

    total_weight = float(adjacency.sum()) / 2

    communities       = detect_communities(graph, weight="weight")
    community_metrics = _community_metrics(
        adjacency      ,
        graph          ,
        best_facilities,
        total_weight   ,
        communities    ,
    )
    cut_labels, cut_metrics = _cut_metrics(
        adjacency      ,
        best_facilities,
        p              ,
        total_weight   ,
        cut_restarts   ,
        cut_max_iter   ,
        seed           ,
    )

    core_numbers = nx.core_number(graph)

    max_level = max(core_numbers.values(), default=0)

    core = {
        node
        for node, level in core_numbers.items()
        if  level == max_level
    }
    core_overlap = len(core & best_facilities)

    dense, _ = densest_subgraph_greedy(adjacency, min_size=3)

    if not dense:
        dense = set(graph)

    dense_nodes = list     (dense)
    induced     = adjacency[np.ix_(dense_nodes, dense_nodes)]

    edge_count = graph.number_of_edges()
    union      = core | dense

    metrics : StructuralMetrics = {
        **community_metrics,
        **cut_metrics      ,

        "k_core_max_level"           : max_level,
        "k_core_core_size"           : len(core),
        "k_core_core_mass"           : len(core)    / max(1, len(adjacency      )),
        "k_core_best_core_recall"    : core_overlap / max(1, len(best_facilities)),
        "k_core_best_core_precision" : core_overlap / max(1, len(core           )),

        "densest_subgraph_size"                             : len(dense),
        "densest_subgraph_average_internal_weighted_degree" : (float(induced.sum()          ) / len(dense      ) if dense      else 0.0),
        "densest_subgraph_edge_percentage"                  : (int(np.count_nonzero(induced)) / (2 * edge_count) if edge_count else 0.0),
        "densest_subgraph_best_overlap"                     : (
            len(dense & best_facilities) / len(best_facilities)
            if   best_facilities
            else float(not dense)
        ),

        "k_core_densest_subgraph_iou" : len(core & dense) / len(union) if union else 1.0,
    }

    return GraphStructure(
        metrics     ,
        communities ,
        cut_labels  ,
        core_numbers,
        core        ,
        dense       ,
    )


def structural_metrics(
    adjacency      : np.ndarray,
    graph          : nx.Graph  ,
    best_facilities: set[int]  ,
    p              : int,

    *,

    cut_restarts: int = 10  ,
    cut_max_iter: int = 1000,
    seed        : int = 42  ,
) -> StructuralMetrics:
    """Return the benchmark metrics without retaining node memberships"""

    return analyze_structure(
        adjacency      ,
        graph          ,
        best_facilities,
        p              ,

        cut_restarts=cut_restarts,
        cut_max_iter=cut_max_iter,
        seed        =seed        ,
    ).metrics

"""P-median facility restrictions derived from elite solution memory"""

from __future__ import annotations

from dataclasses import dataclass
from typing      import TYPE_CHECKING

import numpy    as np
import networkx as nx

from .cooccurrence import (
    build_cooccurrence_graph,
    cooccurrence_matrix     ,
    densest_subgraph_greedy ,
    detect_communities      ,
    select_elite_memory     ,
)
from .partition import max_p_cut_local_search

if TYPE_CHECKING:
    from pymedian import Details, Summary


VARIANT_NAMES = (
    "baseline"                  ,
    "highest_k_core"            ,
    "densest_subgraph"          ,
    "k_core_densest_union"      ,
    "max_p_cut"                 ,
    "community"                 ,
    "nonzero_frequency"         ,
    "top_frequency_k_core_size" ,
    "top_frequency_densest_size",
)


@dataclass(frozen=True)
class ReoptSearchSettings:
    restarts: int   = 8
    max_iter: int   = 25
    factor  : float = 1.0

    top_fraction: float = 0.10
    cut_restarts: int   = 10
    cut_max_iter: int   = 1000
    seed        : int   = 42


@dataclass(frozen=True)
class ReoptVariant:
    allowed_facilities: tuple[int            , ...] | None = None
    partition_groups  : tuple[tuple[int, ...], ...] | None = None


@dataclass(frozen=True)
class ReoptCandidates:
    variants       : dict [str           , ReoptVariant]
    best_facilities: tuple[int           , ...]
    communities    : tuple[frozenset[int], ...]

    memory_size              : int
    top_solution_count       : int
    top_cost_cutoff          : int
    cooccurrence_edges       : int
    cooccurrence_total_weight: int


def extract_reopt_candidates(
    summary: Summary,
    details: Details,

    *,

    top_fraction: float = 0.10,
    cut_restarts: int   = 10  ,
    cut_max_iter: int   = 1000,
    seed        : int   = 42  ,
) -> ReoptCandidates:
    """Build all variant restrictions from the same binary elite memory"""

    memory = details["long_term_memory"]

    if not memory:
        raise ValueError("Long-term memory is empty.")

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be greater than 0 and at most 1.")

    elite     = select_elite_memory     (memory   , top_fraction)
    adjacency = cooccurrence_matrix     (elite    )
    graph     = build_cooccurrence_graph(adjacency)

    edge_count = graph.number_of_edges()

    best = {
        facility - 1
        for facility in summary["tspmed_facilities"]
    }

    n = summary["n"]
    p = summary["p"]

    if edge_count:
        labels, _, _ = max_p_cut_local_search(
            adjacency,
            p        ,

            n_restarts=cut_restarts,
            max_iter  =cut_max_iter,
            seed      =seed        ,
        )
    else:
        labels = np.arange(n) % p

    groups = tuple(
        tuple(
            np.flatnonzero(labels == group).tolist()
        )
        for group in range(p)
    )

    core     = set                    (nx.k_core(graph))
    dense, _ = densest_subgraph_greedy(adjacency, min_size=max(3, p))

    dense = dense or set(graph)

    frequencies     = elite.matrix.sum(axis=0)
    frequency_order = np   .argsort   (-frequencies, stable=True)

    communities = tuple(detect_communities(graph, weight="weight"))
    community   = max  (
        communities,

        key=lambda nodes: (len(nodes & best), len(nodes), -min(nodes)),
    )

    pools = {
        "highest_k_core"       : core ,
        "densest_subgraph"     : dense,
        "k_core_densest_union" : core | dense,

        "nonzero_frequency"          : np.flatnonzero (frequencies) .tolist(),
        "top_frequency_k_core_size"  : frequency_order[: len(core )].tolist(),
        "top_frequency_densest_size" : frequency_order[: len(dense)].tolist(),

        "community" : community,
    }

    variants = {
        "baseline"  : ReoptVariant(),
        "max_p_cut" : ReoptVariant(partition_groups=groups),

        **{
            name : ReoptVariant(tuple(sorted(pool)))
            for name, pool in pools.items()
        },
    }

    return ReoptCandidates(
        variants   =variants   ,
        communities=communities,

        best_facilities   =tuple(sorted(best)),
        memory_size       =len  (memory      ),
        top_solution_count=len  (elite.costs ),
        top_cost_cutoff   =int  (elite.cutoff),

        cooccurrence_edges       =edge_count,
        cooccurrence_total_weight=int(adjacency.sum() // 2),
    )

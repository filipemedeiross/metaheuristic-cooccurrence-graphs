"""Analyze swap connectivity, co-occurrence partitions and costs on geometric TSPs"""

from pathlib         import Path
from functools       import cache
from collections.abc import Sequence
from dataclasses     import dataclass

import numpy    as np
import networkx as nx

from pymedian          import solve_pmedian
from pymedian.encoding import to_one_based , to_binary

from .partition         import max_p_cut_local_search
from .cooccurrence      import cooccurrence_matrix     , select_elite_memory
from .tsplib            import load_geometric_data     , pmedian_solver_input
from .swap_trajectories import Solution, SwapCompletion, complete_swap_memory


@dataclass(frozen=True)
class MemoryStructure:
    adjacency   : np.ndarray
    active_nodes: np.ndarray
    labels      : np.ndarray
    best        : Solution
    cut_share   : float


@dataclass(frozen=True)
class TrajectoryAnalysis:
    name: str

    coordinates: np.ndarray
    distances  : np.ndarray
    completion : SwapCompletion
    costs      : np.ndarray
    full_costs : np.ndarray

    original : MemoryStructure
    completed: MemoryStructure

    @property
    def original_costs(self) -> np.ndarray:
        return self.costs[:self.completion.original_count]


def _memory_structure(
    solutions : Sequence[Solution],
    costs     : np.ndarray        ,
    n : int,
    p : int,

    *,

    cut_restarts : int,
    cut_max_iter : int,
    seed         : int,
) -> MemoryStructure:
    matrix = np.array(
        [
            to_binary(solution, n)
            for solution in solutions
        ]
    )

    adjacency = cooccurrence_matrix(matrix)
    active    = np.flatnonzero(matrix   .any(axis=0))
    connected = np.flatnonzero(adjacency.any(axis=1))

    labels    = np.full(n, -1, dtype=int)
    cut_share = 0.0

    if connected.size:
        labels[connected], cut, internal = max_p_cut_local_search(
            adjacency[np.ix_(connected, connected)],
            p                                      ,

            n_restarts=min(cut_restarts, max(5, 2400 // connected.size)),
            max_iter  =min(cut_max_iter, 800                           ) if connected.size > 400 else cut_max_iter,

            seed=seed,
        )

        cut_share = cut / (cut + internal)

    return MemoryStructure(adjacency, active, labels, solutions[int(costs.argmin())], cut_share)


def analyze_trajectories(
    path : Path   ,
    p    : int = 5,

    *,

    fixed_solutions : Sequence[Sequence[int]] | None = None,
    top_fraction    : float = 0.05,
    restarts        : int   = 10  ,
    max_iter        : int   = 30  ,
    factor          : float = 2.0 ,
    cut_restarts    : int   = 40  ,
    cut_max_iter    : int   = 2000,
    seed            : int   = 42  ,
) -> TrajectoryAnalysis:
    """Compare fixed or elite solver memory before and after adding swap paths"""

    coordinates, distances = load_geometric_data(path)

    n = len(coordinates)
    if not 1 <= p <= n or not 0 < top_fraction <= 1:
        raise ValueError("Require 1 <= p <= n and 0 < top_fraction <= 1.")

    @cache
    def cost(solution: Solution) -> int:
        return int(distances[:, solution].min(axis=1).sum())

    if fixed_solutions is not None or p == n:
        original = (
            [tuple(range(n))]
            if   fixed_solutions is None
            else [
                tuple(sorted(solution))
                for solution in fixed_solutions
            ]
        )

        if not original or any(
            len(set(solution)) != p or len(solution) != p or solution[0] < 0 or solution[-1] >= n
            for solution in original
        ):
            raise ValueError("Fixed solutions must select p distinct in-range facilities.")

        full_costs = np.array(
            [
                cost(solution)
                for solution in original
            ]
        )
    else:
        with pmedian_solver_input(path, p, weights=distances) as solver_path:
            _, details = solve_pmedian(
                solver_path,

                restarts=restarts,
                max_iter=max_iter,
                factor  =factor  ,
            )

        records = details["long_term_memory"] or details["tspmed"]
        priced  = [
            {
                "facilities" : record["facilities"]                             ,
                "cost"       : cost(tuple(np.flatnonzero(record["facilities"]))),
            }
            for record in records
        ]

        if not details["long_term_memory"]:
            priced = [min(priced, key=lambda record: record["cost"])]

        full_costs = np.array([record["cost"] for record in priced])

        elite = select_elite_memory(priced, top_fraction)

        original = [
            tuple(np.flatnonzero(row).tolist())
            for row in elite.matrix
        ]

    completion = complete_swap_memory(original, cost)

    costs = np.array(
        [
            cost(solution)
            for solution in completion.solutions
        ]
    )

    options = {
        "cut_restarts" : cut_restarts,
        "cut_max_iter" : cut_max_iter,
        "seed"         : seed        ,
    }

    before = _memory_structure(original, costs[:len(original)], n, p, **options)
    after  = before

    if len(completion.solutions) > len(original):
        after = _memory_structure(completion.solutions, costs, n, p, **options)

    return TrajectoryAnalysis(
        path.stem  ,
        coordinates,
        distances  ,
        completion ,
        costs      ,
        full_costs ,
        before     ,
        after      ,
    )


def connectivity_rows(analysis: TrajectoryAnalysis) -> list[dict]:
    """Compare swap-graph connectivity, costs and weighted cut quality"""

    completion = analysis.completion

    rows = []
    for name, graph, costs, structure in (
        ("Original" , completion.original_graph , analysis.original_costs, analysis.original ),
        ("Completed", completion.completed_graph, analysis.costs         , analysis.completed),
    ):
        sizes = [
            len(component)
            for component in nx.connected_components(graph)
        ]

        best_groups = {structure.labels[facility] for facility in structure.best} - {-1}

        rows.append({
            "Memory" : name,

            "Solutions"          : len(costs),
            "Swap edges"         : graph.number_of_edges(),
            "Components"         : len(sizes),
            "Largest component"  : max(sizes),
            "Smallest component" : min(sizes),

            "Min cost"             : int  (costs.min   ()     ),
            "Median cost"          : float(np   .median(costs)),
            "Max cost"             : int  (costs.max   ()     ),
            "Cut weight (%)"       : round(100 * structure.cut_share, 2),
            "Groups covering best" : len  (best_groups                 ),
        })

    return rows


def trajectory_rows(analysis: TrajectoryAnalysis) -> list[dict]:
    """Describe each trajectory step with one-based facility and solution IDs"""

    return [
        {
            "From"    : f"S{step.source + 1}",
            "To"      : f"S{step.target + 1}",
            "Removed" : step.removed + 1,
            "Added"   : step.added   + 1,
            "Cost"    : int(analysis.costs[step.target]),

            "Swaps to goal" : step.remaining_swaps,
            "Facilities"    : to_one_based(
                analysis.completion.solutions[step.target]
            ),
        }
        for step in analysis.completion.steps
    ]


def cost_outliers(analysis: TrajectoryAnalysis) -> tuple[dict, list[dict]]:
    """Check completed-memory Tukey outliers against the full solver cost range"""

    q1, q3 = np.quantile(analysis.costs, (0.25, 0.75))
    margin = 1.5 * (q3 - q1)

    lower    = q1 - margin
    upper    = q3 + margin
    full_min = int(analysis.full_costs.min())
    full_max = int(analysis.full_costs.max())

    outliers = []
    for index in np.flatnonzero((analysis.costs < lower) | (analysis.costs > upper)):
        cost = int(analysis.costs[index])

        outliers.append({
            "Solution" : f"S{index + 1}",
            "Cost"     : cost           ,

            "Origin"            : "Original" if index < analysis.completion.original_count else "Trajectory",
            "Facilities"        : to_one_based(analysis.completion.solutions[index])                        ,
            "Lower fence"       : float(lower),
            "Upper fence"       : float(upper),
            "Within full range" : full_min <= cost <= full_max,
        })

    return {
        "Completed memory size" : len  (analysis.costs),
        "Outliers"              : len  (outliers      ),
        "Outliers (%)"          : round(100 * len(outliers) / len(analysis.costs), 2),

        "Full memory min cost" : full_min,
        "Full memory max cost" : full_max,
        "Outside full range"   : sum(not row["Within full range"] for row in outliers),
    }, outliers

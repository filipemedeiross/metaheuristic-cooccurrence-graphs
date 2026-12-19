"""Facility removal using Max-k-Cut partitions of a shared elite memory"""

from pathlib         import Path
from random          import Random
from collections.abc import Iterable

from statistics  import median
from collections import defaultdict
from time        import perf_counter
from functools   import lru_cache, cache
from dataclasses import dataclass, replace

import numpy    as np
import networkx as nx

from pymedian import solve_pmedian

from .orlibrary import load_instance
from .mip       import solve_pmedian_mip
from .partition import max_p_cut_local_search
from .voronoi   import count_voronoi_patterns
from .tsplib    import load_edge_weights, pmedian_solver_input
from .benchmark import _gap_percent     , mean_available      , save_results

from .swap_trajectories import Solution   , complete_swap_memory
from .cooccurrence      import EliteMemory, cooccurrence_matrix , select_elite_memory


SEED = 42

ORIGINAL = "max_k_cut_original"
BASELINE = "baseline_all_facilities"


@dataclass(frozen=True)
class Experiment:
    name: str

    distances      : np.ndarray
    elite          : EliteMemory
    memory_size    : int
    memory_max_cost: int
    reference      : Solution

    search_seconds   : float
    reference_seconds: float
    is_or            : bool


@dataclass(frozen=True)
class Cut:
    labels     : np.ndarray
    memory_size: int

    added   : int  = 0
    fallback: bool = False


def prepare_experiment(
    path   : Path,
    optimum: int | None = None,
) -> Experiment:
    """Use the search settings and distance conventions of notebook 10"""

    settings = dict(
        restarts=10 ,
        max_iter=30 ,
        factor  =0.5,
    )

    started = perf_counter()
    is_or   = path.suffix == ".txt"

    if is_or:
        distances  = load_instance(path, warm_start=False).distances.astype(int)
        _, details = solve_pmedian(path, **settings      )
    else:
        distances = load_edge_weights(path)

        with pmedian_solver_input(path, p=5, weights=distances) as graph:
            _, details = solve_pmedian(graph, **settings)

    memory = details["long_term_memory"]

    if not memory:
        raise ValueError(f"Empty tabu search memory for {path.stem}.")

    for record in memory + details["tspmed"]:
        selected = np.flatnonzero(record["facilities"])

        record["cost"] = int(distances[:, selected].min(axis=1).sum())

    elite = select_elite_memory(memory, fraction=0.10)

    best = min(
        (
            memory
            if   is_or
            else details["tspmed"]
        ),

        key=lambda r: r["cost"],
    )
    reference = tuple(np.flatnonzero(best["facilities"]).tolist())

    searched = perf_counter()

    if is_or and (optimum is None or best["cost"] != optimum):
        result = solve_pmedian_mip(
            distances     ,
            len(reference),

            initial_facilities=reference,
            time_limit_seconds=400      ,
            relative_gap      =0.0      ,
        )

        certified = (
            result.status == "OPTIMAL"
            if   optimum is None
            else result.objective_value == optimum
        )
        if not certified:
            raise RuntimeError(f"No certified reference for {path.stem}.")

        reference = result.facilities

    return Experiment(
        path.stem,
        distances,

        elite    ,
        len(                   memory),
        max(r["cost"] for r in memory),
        reference,

        searched       - started ,
        perf_counter() - searched,
        is_or,
    )


def _partition(
    case     : Experiment          ,
    solutions: tuple[Solution, ...],
) -> np.ndarray:
    n = len(case.distances)
    p = len(case.reference)

    matrix = np.zeros((len(solutions), n), dtype=int)

    np.put_along_axis(
        matrix               ,
        np.asarray(solutions),
        1                    ,

        axis=1,
    )

    nodes  = np.arange(n    ) if case.is_or else np.flatnonzero(matrix.any(axis=0))
    labels = np.full  (n, -1)

    labels[nodes], _, _ = max_p_cut_local_search(
        cooccurrence_matrix(matrix[:, nodes]),
        p                                    ,

        n_restarts=10   if case.is_or else min(40, max(5, 2400 // len(nodes))),
        max_iter  =1000 if case.is_or else 2000                               ,
        seed      =SEED,
    )

    return labels


def _memory_variants(case: Experiment):
    """Classify the original elite once and reuse equivalent partitions"""

    original = tuple(
        tuple(
            np.flatnonzero(row).tolist()
        )
        for row in case.elite.matrix
    )

    @lru_cache(maxsize=4096)
    def cost(solution):
        return int(case.distances[:, solution].min(axis=1).sum())

    mst        =     complete_swap_memory       (original, cost)
    graph      = mst.original_graph
    components = nx .number_connected_components(graph   )

    patterns = count_voronoi_patterns(
        case.elite    ,
        case.distances,
    )

    category = "WORK" if patterns == 1 else "NOT WORK"
    if components == 1:
        category = "UNNECESSARY"

    @cache
    def cut(solutions):
        return Cut(
            _partition(case, solutions),
                   len(      solutions),
                   len(      solutions) - len(original),
        )

    cuts          = {ORIGINAL : cut(original)}
    range_guard   = {}
    voronoi_guard = {}

    original_cut = replace(cuts[ORIGINAL], fallback=category == "NOT WORK")

    fallback = None
    for method in ("mst", "pairwise"):
        completed = mst.solutions

        if method == "pairwise" and components > 2:
            completed = complete_swap_memory(original, cost, pairwise=True).solutions

        partition = cut(completed)

        cuts         [f"max_k_cut_{method}_trajectory"   ] = partition
        voronoi_guard[f"max_k_cut_{method}_voronoi_guard"] = (
            partition if category == "WORK" else original_cut
        )

        if any(
            cost(s) > case.memory_max_cost
            for s in completed[len(original):]
        ):
            if fallback is None:
                best = (
                    original.index(case.reference)
                    if   not case.is_or and case.reference in original
                    else 0
                )

                indices = sorted(nx.node_connected_component(graph, best))
                subset  = tuple (original[i] for i in indices)

                fallback = Cut(
                    _partition(case, subset),
                           len(      subset),

                    fallback=True,
                )

            partition = fallback

        range_guard[f"max_k_cut_{method}_range_guard"] = partition

    return category, components, patterns, cuts | range_guard | voronoi_guard


def _replacement_pools(
    case: Experiment    ,
    cuts: dict[str, Cut],

    position: int,
):
    removed = case.reference[position]

    available = np.setdiff1d(
        np.arange(len(case.distances)),
                      case.reference  ,
    )

    pools = {BASELINE : available}
    for name, cut in cuts.items():
        group = cut.labels[removed]

        pools[name] = (
            available[cut.labels[available] == group]
            if   group >= 0
            else available[:0]
        )

    best       = np.flatnonzero(case.elite.matrix[0]) if case.is_or else case.reference
    candidates = np.setdiff1d  (available, best     )

    size = min(len(pools[ORIGINAL]), len(candidates))

    key = f"{SEED}|{case.name}|{position}|{removed}|random_original_pool_size"
    rng = Random(SEED + sum(i * ord(c) for i, c in enumerate(key, 1)))

    nearest = np.argsort(
        case.distances[
            removed   ,
            candidates,
        ],

        kind="stable",
    )

    pools["random_original_pool_size" ] =    sorted(rng.sample(candidates.tolist(), size))
    pools["nearest_original_pool_size"] = np.sort  (           candidates[nearest[:size]])

    return pools


def benchmark_case(case: Experiment) -> list[dict]:
    """Forbid one facility and optimize the single free position by enumeration"""

    started           = perf_counter()
    category, components, patterns, cuts = _memory_variants(case)
    structure_seconds = perf_counter() - started

    distances = case.distances
    reference = case.reference

    n = len(distances)
    p = len(reference)

    reference_cost = int(distances[:, reference].min(axis=1).sum())

    common = {
        "instance"       : case.name,
        "instance_group" : category ,

        "n" : n,
        "p" : p,

        "original_component_count" : components,
        "voronoi_patterns"         : patterns  ,
        "memory_size"              :     case.memory_size  ,
        "elite_size"               : len(case.elite.matrix),

        "reference_source"      : "exact_optimum" if case.is_or else "metaheuristic_best_solution",
        "reference_cost"        : reference_cost                        ,
        "reference_facilities":  " ".join(str(i + 1) for i in reference),

        "search_seconds"    : case.search_seconds   ,
        "reference_seconds" : case.reference_seconds,
        "structure_seconds" :      structure_seconds,
    }

    positions = (
        Random(SEED).sample(range(p), min(3, p))
        if   case.is_or
        else range(p)
    )

    rows = []
    for position in positions:
        fixed      = reference[:position] + reference[position + 1:]
        fixed_cost = distances[:, fixed ].min(axis=1)

        pools = _replacement_pools(case, cuts, position)

        for variant, pool in pools.items():
            started = perf_counter()

            objective = replacement = None
            if len(pool):
                costs = np.minimum(
                    fixed_cost[:, None],
                    distances [:, pool],
                ).sum(axis=0)

                index = costs.argmin()

                objective   = int(costs[index])
                replacement = int(pool [index]) + 1

            elapsed = perf_counter() - started
            if variant == BASELINE:
                baseline = objective

            cut = cuts.get(variant)

            rows.append({
                **common,

                "removal_position" :           position     ,
                "removed_facility" : reference[position] + 1,

                "variant" : variant,
                "status"  : "OPTIMAL" if len(pool) else "INFEASIBLE_POOL",

                "replacement_facility"             : replacement,
                "objective_value"                  : objective  ,
                "baseline_objective_value"         : baseline   ,
                "gap_to_baseline_percent"          : _gap_percent(objective, baseline      ),
                "degradation_vs_reference_percent" : _gap_percent(objective, reference_cost),

                "candidate_facility_count"    : len(pool)    ,
                "candidate_facility_fraction" : len(pool) / n,

                "analysis_memory_size"            : cut.memory_size if cut else None,
                "trajectory_added_solution_count" : cut.added       if cut else 0   ,

                "guard_fallback_used"   : int(cut is not None and cut.fallback),
                "total_variant_seconds" : elapsed,
            })

    return rows


def _class_metrics(runs: list[dict]) -> dict:
    """Report solved counts first, then mean gaps in the same class order"""

    solved = {}
    gaps   = {}

    for group in ("UNNECESSARY", "WORK", "NOT WORK"):
        suffix = group.lower().replace(" ", "_")

        subset = [
            r
            for r in runs
            if  r["instance_group"] == group
        ]

        solved[f"solved_reoptimization_instances_{suffix}"] = sum           (r["status"                 ] == "OPTIMAL" for r in subset)
        gaps  [f"mean_gap_to_baseline_percent_{suffix}"   ] = mean_available(r["gap_to_baseline_percent"]              for r in subset)

    return solved | gaps


def aggregate_variants(
    rows: Iterable[dict],

    *,

    by_group: bool = False,
) -> list[dict]:
    """Keep empty pools in the scenario counts and omit them from gap statistics"""

    groups = defaultdict(list)

    for row in rows:
        groups[row["variant"]].append(row)

    if by_group:
        return [
            {
                "variant" : variant,

                **_class_metrics(runs),
            }
            for variant, runs in groups.items()
        ]

    summary = []
    for variant, runs in groups.items():
        gaps = [
                r["gap_to_baseline_percent"]
            for r in runs
            if  r["gap_to_baseline_percent"] is not None
        ]

        summary.append({
            "variant" : variant,

            "source_instances"         : len({r["instance"] for r in runs}),
            "reoptimization_instances" : len(                        runs ),

            "solved_reoptimization_instances" : sum(r["status"] == "OPTIMAL"         for r in runs),
            "infeasible_pools"                : sum(r["status"] == "INFEASIBLE_POOL" for r in runs),

            "baseline_hits"                  : gaps.count(0),
            "mean_gap_to_baseline_percent"   : mean_available(gaps              ),
            "median_gap_to_baseline_percent" : median        (gaps              ) if gaps else None,
            "max_gap_to_baseline_percent"    : max           (gaps, default=None),

            **{
                f"mean_{metric}" : mean_available(r[metric] for r in runs)
                for metric in (
                    "degradation_vs_reference_percent",
                    "candidate_facility_count"        ,
                    "candidate_facility_fraction"     ,
                    "trajectory_added_solution_count" ,
                    "guard_fallback_used"             ,
                    "total_variant_seconds"           ,
                )
            },
        })

    return summary


def save_experiment(rows: list[dict], prefix: Path):
    aggregate = aggregate_variants(rows)
    by_group  = aggregate_variants(rows, by_group=True)

    for suffix, data in (
        ("raw"              , rows     ),
        ("aggregate"        , aggregate),
        ("variant_aggregate", by_group ),
    ):
        save_results(
            data                                           ,
            prefix.with_name(f"{prefix.name}_{suffix}.csv"),

            float_precision=3,
        )

    return aggregate, by_group

"""Exact p-median reoptimization after removing one open facility"""

from pathlib         import Path
from collections     import defaultdict
from time            import perf_counter
from dataclasses     import asdict  , dataclass   , replace
from collections.abc import Callable, Iterable    , Mapping
from contextlib      import AbstractContextManager, nullcontext

import numpy as np

from pymedian import solve_pmedian

from .mip              import solve_pmedian_mip
from .benchmark        import _gap_percent       , mean_available
from .pmedian_graph    import read_instance_edges, shortest_path_distances
from .reopt_candidates import ReoptCandidates    , ReoptSearchSettings, extract_reopt_candidates


REMOVAL_VARIANTS = (
    "baseline"            ,
    "max_p_cut"           ,
    "highest_k_core"      ,
    "densest_subgraph"    ,
    "k_core_densest_union",
    "community"           ,
)


@dataclass(frozen=True)
class FacilityRemovalSettings(ReoptSearchSettings):
    exact_time_limit_seconds : float = 400
    reopt_time_limit_seconds : float = 180
    removed_facility_position: int   = 0


@dataclass
class FacilityRemovalRow:
    instance       : str
    best_known_cost: int | None
    variant        : str        = ""
    status         : str        = "ERROR"
    objective_value: int | None = None

    degradation_vs_exact_percent     : float | None = None
    gap_to_forbidden_baseline_percent: float | None = None
    replacement_candidate_count      : int   | None = None
    candidate_facility_count         : int   | None = None
    candidate_facility_fraction      : float | None = None
    removed_facility                 : int   | None = None
    replacement_facility             : int   | None = None

    n: int | None = None
    p: int | None = None

    exact_original_status                   : str   | None = None
    exact_original_objective                : int   | None = None
    exact_original_gap_to_best_known_percent: float | None = None
    exact_model_build_seconds               : float | None = None
    exact_solve_seconds                     : float | None = None
    metaheuristic_best_cost                 : int   | None = None
    metaheuristic_gap_to_exact_percent      : float | None = None
    metaheuristic_exact_overlap_fraction    : float | None = None

    metaheuristic_best_facilities: tuple[int, ...] | None = None

    metaheuristic_runtime_seconds       : float | None = None
    structure_extraction_runtime_seconds: float | None = None
    pre_reoptimization_seconds          : float | None = None

    memory_size              : int | None = None
    top_solution_count       : int | None = None
    top_cost_cutoff          : int | None = None
    cooccurrence_edges       : int | None = None
    cooccurrence_total_weight: int | None = None
    removed_facility_position: int | None = None
    fixed_facilities         : tuple[int, ...] | None = None
    replacement_candidates   : tuple[int, ...] | None = None

    model_build_seconds  : float | None = None
    solve_seconds        : float | None = None
    total_variant_seconds: float | None = None
    full_pipeline_seconds: float | None = None

    error_message: str = ""


def _solve_replacement(
    row      : FacilityRemovalRow,
    distances: np.ndarray        ,
    pool     : Iterable[int]     ,

    time_limit_seconds: float,
) -> None:
    fixed        = set(row.fixed_facilities)
    replacements = set(pool                ) - fixed - {row.removed_facility}

    allowed = sorted(fixed | replacements)

    row.replacement_candidates      = tuple(sorted(replacements))
    row.replacement_candidate_count = len  (replacements        )
    row.candidate_facility_count    = len  (allowed             )
    row.candidate_facility_fraction = len  (allowed             ) / row.n

    row.full_pipeline_seconds = row.pre_reoptimization_seconds

    if not replacements:
        row.status        = "INFEASIBLE_POOL"
        row.error_message = "No replacement candidates after excluding the removed and fixed facilities."

        return

    try:
        result = solve_pmedian_mip(
            distances,
            row.p    ,

            allowed_facilities=allowed             ,
            fixed_facilities  =row.fixed_facilities,
            time_limit_seconds=time_limit_seconds  ,
            relative_gap      =0.0,
        )
    except Exception as exc:
        row.error_message = f"{type(exc).__name__}: {exc}"
        return

    row.status                = result.status
    row.model_build_seconds   = result.model_build_seconds
    row.solve_seconds         = result.solve_seconds
    row.total_variant_seconds = result.model_build_seconds + result.solve_seconds

    row.full_pipeline_seconds += row.total_variant_seconds

    if result.objective_value is None:
        row.error_message = f"HiGHS returned {result.status} without an incumbent."
        return

    (row.replacement_facility,) = set(result.facilities) - fixed

    row.objective_value              = round       (result.objective_value)
    row.degradation_vs_exact_percent = _gap_percent(row   .objective_value, row.exact_original_objective)


def _replacement_pools(
    candidates: ReoptCandidates,
    n         : int,
    removed   : int,
    fixed     : tuple[int, ...],
) -> dict[str, Iterable[int]]:
    return {
        "baseline" : range(n),

        "max_p_cut" : next(
            group
            for group   in candidates.variants["max_p_cut"].partition_groups
            if  removed in group
        ),
        "community" : max(
            candidates.communities,
            key=lambda group: (len(group.intersection(fixed)), len(group), -min(group)),
        ),

        **{
            name : candidates.variants[name].allowed_facilities
            for name in (
                "highest_k_core"      ,
                "densest_subgraph"    ,
                "k_core_densest_union",
            )
        },
    }


def benchmark_facility_removal(
    path           : Path,
    best_known_cost: int | None,

    *,

    settings        : FacilityRemovalSettings,
    prepare_instance: Callable[[Path], AbstractContextManager[Path]] = nullcontext,
) -> list[dict]:
    """Reoptimize all replacement pools from the same certified original solution"""

    position = settings.removed_facility_position

    common = FacilityRemovalRow(
        path.stem      ,
        best_known_cost,

        removed_facility_position=position,
    )

    started = perf_counter()

    try:
        with prepare_instance(path) as solver_path:
            n, _, p, edges = read_instance_edges(solver_path)

            common.n = n
            common.p = p
            if not 0 <= position < p:
                raise ValueError(f"Removed facility position {position} is outside [0, {p}).")

            distances = shortest_path_distances(n, edges, solver_path)

            meta_started     = perf_counter ()
            summary, details = solve_pmedian(
                solver_path,

                restarts      =settings.restarts,
                max_iter      =settings.max_iter,
                factor        =settings.factor  ,
                details_format="binary"         ,
            )

            common.metaheuristic_runtime_seconds = perf_counter() - meta_started

        best = tuple(
            sorted(
                facility - 1 for facility in summary["tspmed_facilities"]
            )
        )

        common.metaheuristic_best_facilities = best
        common.metaheuristic_best_cost       = int(summary["tspmed_cost"])

        exact = solve_pmedian_mip(
            distances,
            p        ,

            initial_facilities=best                             ,
            time_limit_seconds=settings.exact_time_limit_seconds,
            relative_gap      =0.0,
        )

        common.exact_original_status     = exact.status
        common.exact_model_build_seconds = exact.model_build_seconds
        common.exact_solve_seconds       = exact.solve_seconds

        if exact.objective_value is not None:
            common.exact_original_objective = round(exact.objective_value)

            common.exact_original_gap_to_best_known_percent = _gap_percent(
                common.exact_original_objective, best_known_cost
            )

        if exact.status != "OPTIMAL":
            raise ValueError(f"The original model requires an optimal solution. HiGHS returned {exact.status}.")

        common.metaheuristic_gap_to_exact_percent = _gap_percent(
            common.metaheuristic_best_cost, common.exact_original_objective
        )

        common.metaheuristic_exact_overlap_fraction = len(set(best).intersection(exact.facilities)) / p

        removed                 = exact.facilities[position]
        common.removed_facility = removed
        common.fixed_facilities = tuple(facility for facility in exact.facilities if facility != removed)

        structure_started = perf_counter()
        candidates        = extract_reopt_candidates(
            summary,
            details,

            top_fraction=settings.top_fraction,
            cut_restarts=settings.cut_restarts,
            cut_max_iter=settings.cut_max_iter,
            seed        =settings.seed        ,
        )

        pools    = _replacement_pools(candidates, n, removed, common.fixed_facilities)
        finished = perf_counter      ()

        common.structure_extraction_runtime_seconds = finished - structure_started
        common.pre_reoptimization_seconds           = finished - started
        common.memory_size                          = candidates.memory_size
        common.top_solution_count                   = candidates.top_solution_count
        common.top_cost_cutoff                      = candidates.top_cost_cutoff
        common.cooccurrence_edges                   = candidates.cooccurrence_edges
        common.cooccurrence_total_weight            = candidates.cooccurrence_total_weight
    except Exception as exc:
        common.status        =  "PIPELINE_ERROR"
        common.error_message = f"{type(exc).__name__}: {exc}"

        return [asdict(replace(common, variant=name)) for name in REMOVAL_VARIANTS]

    rows = []
    for name in REMOVAL_VARIANTS:
        row = replace(common, variant=name)

        _solve_replacement(
            row        ,
            distances  ,
            pools[name],

            settings.reopt_time_limit_seconds,
        )

        rows.append(row)

    baseline = rows[0].objective_value
    for row in rows:
        row.gap_to_forbidden_baseline_percent = _gap_percent(row.objective_value, baseline)

    return [asdict(row) for row in rows]


def aggregate_facility_removal(rows: list[dict]) -> list[dict]:
    by_variant = defaultdict(list)

    for row in rows:
        by_variant[row["variant"]].append(row)

    metrics = {
        "mean_replacement_candidate_count"   : "replacement_candidate_count"      ,
        "mean_candidate_facility_fraction"   : "candidate_facility_fraction"      ,
        "mean_total_variant_seconds"         : "total_variant_seconds"            ,
        "mean_full_pipeline_seconds"         : "full_pipeline_seconds"            ,
        "mean_degradation_vs_exact_pct"      : "degradation_vs_exact_percent"     ,
        "mean_gap_to_forbidden_baseline_pct" : "gap_to_forbidden_baseline_percent",
    }

    return [
        {
            "variant" : name,

            "instances"         : len({row["instance"       ]              for row in runs}),
            "solved_instances"  : sum( row["objective_value"] is not None  for row in runs ),
            "optimal_instances" : sum( row["status"         ] == "OPTIMAL" for row in runs ),

            **{
                output : mean_available(row[column] for row in runs)
                for output, column in metrics.items()
            },
        }
        for name, runs in by_variant.items()
    ]


def run_facility_removal(
    paths: Iterable[Path],

    *,

    settings        : FacilityRemovalSettings,
    references      : Mapping [str, int] | None                      = None       ,
    prepare_instance: Callable[[Path], AbstractContextManager[Path]] = nullcontext,
) -> tuple[list[dict], list[dict]]:
    """Return raw and aggregate results in instance and variant order"""

    rows = []
    for path in paths:
        rows.extend(benchmark_facility_removal(
            path                                                         ,
            references.get(path.name) if references is not None else None,

            settings        =settings        ,
            prepare_instance=prepare_instance,
        ))

    if references is None:
        for row in rows:
            del row["best_known_cost"], row["exact_original_gap_to_best_known_percent"]

    return rows, aggregate_facility_removal(rows)

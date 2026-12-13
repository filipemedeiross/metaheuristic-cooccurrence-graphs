"""Run and summarize p-median reoptimization on perturbed graphs"""

from pathlib     import Path
from collections import defaultdict
from time        import perf_counter
from dataclasses import dataclass, asdict, replace

from collections.abc import Callable    , Iterable, Mapping
from contextlib      import AbstractContextManager, nullcontext

import numpy as np

from pymedian import solve_pmedian

from .mip           import solve_pmedian_mip
from .pmedian_graph import load_perturbed_distances
from .benchmark     import _gap_percent, mean_available, save_results

from .reopt_candidates import (
    ReoptSearchSettings,
    ReoptVariant       ,

    VARIANT_NAMES,

    extract_reopt_candidates,
)


@dataclass(frozen=True)
class ReoptimizationSettings(ReoptSearchSettings):
    perturbation_delta: float = 0.10
    affected_fraction : float = 0.10
    time_limit_seconds: float = 400


@dataclass
class ReoptimizationRow:
    instance: str

    best_known_cost: int | None
    n              : int | None = None
    p              : int | None = None

    metaheuristic_best_cost              : int   | None = None
    metaheuristic_gap_percent            : float | None = None
    metaheuristic_runtime_seconds        : float | None = None
    structure_extraction_runtime_seconds : float | None = None
    perturbation_runtime_seconds         : float | None = None
    pre_reoptimization_seconds           : float | None = None
    previous_solution_perturbed_objective: int   | None = None
    previous_solution_degradation_percent: float | None = None

    memory_size               : int   | None = None
    top_solution_count        : int   | None = None
    top_cost_cutoff           : int   | None = None
    cooccurrence_edges        : int   | None = None
    cooccurrence_total_weight : int   | None = None
    nonzero_frequency_count   : int   | None = None
    nonzero_frequency_fraction: float | None = None

    variant: str = ""

    candidate_facility_count         : int   | None = None
    candidate_facility_fraction      : float | None = None
    partition_group_count            : int   | None = None
    objective_value                  : int   | None = None
    improvement_over_previous_percent: float | None = None
    gap_to_unrestricted_percent      : float | None = None
    model_build_seconds              : float | None = None
    solve_seconds                    : float | None = None
    full_pipeline_seconds            : float | None = None

    status       : str = "ERROR"
    error_message: str = ""


def _solve_variant(
    row      : ReoptimizationRow,
    variant  : ReoptVariant,
    distances: np.ndarray  ,

    p                 : int  ,
    previous_cost     : int  ,
    time_limit_seconds: float,
) -> None:
    allowed = variant.allowed_facilities
    groups  = variant.partition_groups

    n     = len(distances)
    count = n if allowed is None else len(allowed)

    row.candidate_facility_count    = count
    row.candidate_facility_fraction = count / n

    row.partition_group_count = len(groups) if groups is not None else None
    row.full_pipeline_seconds = row.pre_reoptimization_seconds

    if count < p:
        row.status        =  "INFEASIBLE_POOL"
        row.error_message = f"Candidate facility pool smaller than p ({count} < {p})."
        return

    try:
        result = solve_pmedian_mip(
            distances,
            p        ,

            time_limit_seconds=time_limit_seconds,
            allowed_facilities=allowed,
            partition_groups  =groups ,
        )
    except Exception as exc:
        row.error_message = f"{type(exc).__name__}: {exc}"
        return

    row.status                = result.status
    row.model_build_seconds   = result.model_build_seconds
    row.solve_seconds         = result.solve_seconds
    row.full_pipeline_seconds = (
        (row.pre_reoptimization_seconds or 0.0) + result.model_build_seconds + result.solve_seconds
    )

    if result.objective_value is None:
        row.error_message = f"HiGHS returned {result.status} without an incumbent."
        return

    row.objective_value = round(result.objective_value)

    gap = _gap_percent(
        row.objective_value,
        previous_cost      ,
    )

    row.improvement_over_previous_percent = -gap if gap else gap


def benchmark_reoptimization(
    path           : Path      ,
    best_known_cost: int | None,

    *,

    settings         : ReoptimizationSettings,
    perturbation_seed: int                   ,

    prepare_instance: Callable[[Path], AbstractContextManager[Path]] = nullcontext,
) -> list[dict]:
    """Find candidates once and solve every variant on the same perturbed distances"""

    common = ReoptimizationRow(path.stem, best_known_cost)

    try:
        with prepare_instance(path) as solver_path:
            meta_started = perf_counter()

            summary, details = solve_pmedian(
                solver_path,

                restarts      =settings.restarts,
                max_iter      =settings.max_iter,
                factor        =settings.factor  ,
                details_format="binary"         ,
            )

            structure_started = perf_counter()

            common.metaheuristic_runtime_seconds = structure_started - meta_started

            common.n = int(summary["n"])
            common.p = int(summary["p"])
            cost     = int(summary["tspmed_cost"])

            common.metaheuristic_best_cost   = cost
            common.metaheuristic_gap_percent = _gap_percent(cost, best_known_cost)

            candidates = extract_reopt_candidates(
                summary,
                details,

                top_fraction=settings.top_fraction,
                cut_restarts=settings.cut_restarts,
                cut_max_iter=settings.cut_max_iter,
                seed        =settings.seed        ,
            )

            common.memory_size               = candidates.memory_size
            common.top_solution_count        = candidates.top_solution_count
            common.top_cost_cutoff           = candidates.top_cost_cutoff
            common.cooccurrence_edges        = candidates.cooccurrence_edges
            common.cooccurrence_total_weight = candidates.cooccurrence_total_weight

            common.nonzero_frequency_count    = len(candidates.variants["nonzero_frequency"].allowed_facilities or ())
            common.nonzero_frequency_fraction = common.nonzero_frequency_count / common.n

            perturbation_started = perf_counter()

            common.structure_extraction_runtime_seconds = perturbation_started - structure_started

            distances = load_perturbed_distances(
                solver_path,

                delta            =settings.perturbation_delta,
                seed             =perturbation_seed          ,
                affected_fraction=settings.affected_fraction ,
            )

            previous_cost = int(distances[:, candidates.best_facilities].min(axis=1).sum())

            finished = perf_counter()

            common.perturbation_runtime_seconds          = finished - perturbation_started
            common.pre_reoptimization_seconds            = finished - meta_started
            common.previous_solution_perturbed_objective =              previous_cost
            common.previous_solution_degradation_percent = _gap_percent(previous_cost, cost)
    except Exception as exc:
        common.status        =  "PIPELINE_ERROR"
        common.error_message = f"{type(exc).__name__}: {exc}"

        return [
            asdict(replace(common, variant=name))
            for name in VARIANT_NAMES
        ]

    rows = []
    for name, variant in candidates.variants.items():
        row = replace(common, variant=name)

        _solve_variant(
            row                        ,
            variant                    ,
            distances                  ,
            common.p                   ,
            previous_cost              ,
            settings.time_limit_seconds,
        )

        rows.append(row)

    baseline = rows[0]
    for row in rows:
        row.gap_to_unrestricted_percent = _gap_percent(
            row     .objective_value,
            baseline.objective_value,
        )

    return [asdict(row) for row in rows]


def aggregate_reoptimization(rows: list[dict]) -> list[dict]:
    """Summarize candidate sizes, solution quality and MIP time for each variant"""

    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)

    metrics = {
        "mean_candidate_facility_fraction"   : "candidate_facility_fraction"      ,
        "mean_objective_value"               : "objective_value"                  ,
        "mean_improvement_over_previous_pct" : "improvement_over_previous_percent",
        "mean_gap_to_unrestricted_pct"       : "gap_to_unrestricted_percent"      ,
    }

    aggregate = []
    for variant in VARIANT_NAMES:
        runs = groups.get(variant)

        if not runs:
            continue

        aggregate.append({
            "variant" : variant,

            "instances"        : len({row["instance"       ]             for row in runs}),
            "solved_instances" : sum( row["objective_value"] is not None for row in runs ),

            **{
                output : mean_available(r[column] for r in runs)
                for output, column in metrics.items()
            },

            "mean_total_variant_seconds" : mean_available(
                row["model_build_seconds"] + row["solve_seconds"]
                for row in runs
                if  row["model_build_seconds"] is not None and row["solve_seconds"] is not None
            ),
        })

    return aggregate


def run_reoptimization(
    paths: Iterable[Path],

    *,

    settings        : ReoptimizationSettings,
    references      : Mapping [str, int] | None                      = None       ,
    prepare_instance: Callable[[Path], AbstractContextManager[Path]] = nullcontext,
) -> tuple[list[dict], list[dict]]:
    """Return per-instance results and variant summaries for the input order"""

    references = references if references is not None else {}

    rows = []

    for offset, path in enumerate(paths):
        rows.extend(
            benchmark_reoptimization(
                               path      ,
                references.get(path.name),

                settings         =settings              ,
                perturbation_seed=settings.seed + offset,
                prepare_instance =prepare_instance      ,
            )
        )

    return rows, aggregate_reoptimization(rows)


def save_reoptimization_results(
    rows            : list[dict],
    aggregate       : list[dict],
    output_directory: Path,

    *,

    prefix                   : str,
    raw_exclude_columns      : tuple[str, ...] = (),
    aggregate_exclude_columns: tuple[str, ...] = (),
) -> None:
    """Write the per-instance runs and variant aggregate with fixed decimal precision"""

    exclude = raw_exclude_columns
    if not any(row["error_message"] for row in rows):
        exclude += ("error_message",)

    save_results(
        rows                                  ,
        output_directory / f"{prefix}_raw.csv",

        exclude_columns=exclude,
        float_precision=3      ,
    )

    save_results(
        aggregate                                   ,
        output_directory / f"{prefix}_aggregate.csv",

        exclude_columns=aggregate_exclude_columns,
        float_precision=3,
    )

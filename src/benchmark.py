"""Benchmark runners, summaries and CSV output for p-median experiments"""

import csv

from pathlib         import Path
from collections.abc import Iterable
from collections     import defaultdict
from time            import perf_counter
from statistics      import fmean , pstdev
from dataclasses     import asdict, dataclass
from tempfile        import TemporaryDirectory


def _instance_dimensions(path: Path) -> tuple[int, int]:
    with path.open() as file:
        n, _, p = map(int, file.readline().split())

    return n, p


def _gap_percent(cost: float | None, reference: int | None) -> float | None:
    if cost is None or reference is None or reference == 0:
        return None

    return 100 * (cost - reference) / reference


def mean_available(values: Iterable[float | None]) -> float | None:
    available = [
        value
        for value in     values
        if  value is not None
    ]

    return fmean(available) if available else None


@dataclass
class MipBenchmarkRow:
    instance: str

    best_known_value: int   | None
    n               : int   | None = None
    m               : int   | None = None
    p               : int   | None = None
    warm_start_cost : int   | None = None
    objective_value : int   | None = None
    total_seconds   : float | None = None

    status: str = "ERROR"
    error : str = ""


@dataclass
class TsBenchmarkRow:
    instance: str

    best_known_cost: int   | None
    n              : int   | None = None
    p              : int   | None = None
    best_cost      : int   | None = None
    runtime_seconds: float | None = None
    memory_size    : int   | None = None
    gap_percent    : float | None = None

    error: str = ""


def benchmark_mip(
    path            : Path,
    best_known_value: int | None,

    *,

    time_limit_seconds: float,
    warm_start        : bool ,
) -> dict:
    """Run the exact MIP for one instance"""

    from .orlibrary import load_instance
    from .mip       import solve_pmedian_mip

    row = MipBenchmarkRow(path.stem, best_known_value)

    started = perf_counter()
    try:
        instance = load_instance(path, warm_start=warm_start)

        row.n = instance.n
        row.m = instance.m
        row.p = instance.p

        initial = instance.initial_facilities
        if initial is not None:
            row.warm_start_cost = int(
                instance.distances[:, initial].min(axis=1).sum()
            )

        result = solve_pmedian_mip(
            instance.distances,
            instance.p        ,

            time_limit_seconds=time_limit_seconds,
            initial_facilities=initial           ,
        )

        if result.objective_value is not None:
            row.objective_value = int(result.objective_value)

        row.total_seconds = perf_counter() - started
        row.status        = result.status

    except Exception as exc:
        row.error = f"{type(exc).__name__}: {exc}"

    return asdict(row)


def summarize_mip_results(rows: list[dict]) -> dict:
    """Summarize exact MIP runs, including certified and reference optima"""

    solved     = [row                  for row in rows   if row["objective_value" ] is not None]
    referenced = [row                  for row in solved if row["best_known_value"] is not None]
    times      = [row["total_seconds"] for row in rows   if row["total_seconds"   ] is not None]

    gaps = [
        _gap_percent(
            row["objective_value" ],
            row["best_known_value"],
        )
        for row in referenced
        if  row["best_known_value"] != 0
    ]

    return {
        "Instances"       : len(rows  ),
        "With a solution" : len(solved),
        "Proven optimal"  : sum(row["status"] == "OPTIMAL" for row in rows),

        "Match published optimum" : sum(
            row["objective_value"] == row["best_known_value"]
            for row in referenced
        ),

        "Mean total time (s)"       : fmean(times) if times else None,
        "Mean gap to reference (%)" : fmean(gaps ) if gaps  else None,
    }


def benchmark_ts(
    path           : Path      ,
    best_known_cost: int | None,

    *,

    restarts: int  ,
    max_iter: int  ,
    factor  : float,
) -> dict:
    """Run multistart tabu search once"""

    import pymedian

    row = TsBenchmarkRow(path.stem, best_known_cost)

    started = perf_counter()
    try:
        row.n, row.p = _instance_dimensions(path)

        summary, _ = pymedian.solve_pmedian(
            path,

            restarts      =restarts ,
            max_iter      =max_iter ,
            factor        =factor   ,
            details_format="indices",
        )

        cost = int(summary["tspmed_cost"])

        row.memory_size = int         (summary["long_term_mem"])
        row.gap_percent = _gap_percent(cost, best_known_cost   )
        row.best_cost   = cost
    except Exception as exc:
        row.error = f"{type(exc).__name__}: {exc}"

    row.runtime_seconds = perf_counter() - started

    return asdict(row)


def summarize_ts_results(rows: list[dict]) -> list[dict]:
    """Aggregate successful runs in instance order, using population deviations"""

    groups = defaultdict(list)
    for row in rows:
        groups[row["instance"]].append(row)

    summaries = []

    for instance, runs in groups.items():
        successful = [
            row
            for row in runs
            if  row["best_cost"] is not None
        ]

        first = runs[0]

        summary = {
            "instance" : instance,

            "n"               : first["n"],
            "p"               : first["p"],
            "best_known_cost" : first["best_known_cost"],

            "best_cost_obtained"   : None,
            "mean_cost"            : None,
            "mean_runtime_seconds" : None,
            "mean_memory_size"     : None,
            "std_cost"             : None,
            "std_runtime_seconds"  : None,
            "best_runtime_seconds" : None,

            "failed_runs" : len(runs) - len(successful),

            "best_gap_percent" : None,
            "mean_gap_percent" : None,
        }

        if successful:
            costs = [row["best_cost"      ] for row in successful]
            times = [row["runtime_seconds"] for row in successful]

            best = min(successful, key=lambda r: (r["best_cost"], r["runtime_seconds"]))

            summary.update(
                n                 =best["n"],
                p                 =best["p"],
                best_cost_obtained=best["best_cost"],

                mean_cost           =fmean(costs),
                mean_runtime_seconds=fmean(times),
                mean_memory_size    =fmean(row["memory_size"] for row in successful),

                std_cost           =pstdev(costs),
                std_runtime_seconds=pstdev(times),

                best_runtime_seconds=best["runtime_seconds"],

                best_gap_percent=_gap_percent(best["best_cost"], first["best_known_cost"]),
                mean_gap_percent=_gap_percent(fmean(costs)     , first["best_known_cost"]),
            )

        summaries.append(summary)

    return summaries


def benchmark_interpretability(
    path           : Path      ,
    best_known_cost: int | None,

    *,

    restarts    : int   = 8   ,
    max_iter    : int   = 25  ,
    factor      : float = 1.0 ,
    top_fraction: float = 0.1 ,
    cut_restarts: int   = 10  ,
    cut_max_iter: int   = 1000,
    seed        : int   = 42  ,
) -> dict:
    """Run tabu search and measure the structure of its elite solution memory"""

    from .cooccurrence import (
        build_cooccurrence_graph,
        cooccurrence_matrix     ,
        select_elite_memory     ,
    )

    from .interpretability import StructuralMetrics, structural_metrics


    row = {
        "instance" : path.stem,
        "n"        : None,
        "p"        : None,

        "best_known_cost"                      : best_known_cost,
        "best_cost"                            : None,
        "gap_percent"                          : None,
        "memory_size"                          : None,
        "top_solution_count"                   : None,
        "top_cost_cutoff"                      : None,
        "cooccurrence_edges"                   : None,
        "cooccurrence_total_weight"            : None,
        "metaheuristic_runtime_seconds"        : None,
        "structure_extraction_runtime_seconds" : None,
        "total_pipeline_runtime_seconds"       : None,

        **dict.fromkeys(StructuralMetrics.__annotations__),

        "status"        : "error",
        "error_message" : None   ,
    }

    started = perf_counter()
    try:
        row["n"], row["p"] = _instance_dimensions(path)

        from pymedian import solve_pmedian

        started          = perf_counter ()
        summary, details = solve_pmedian(
            path,

            restarts      =restarts,
            max_iter      =max_iter,
            factor        =factor  ,
            details_format="binary",
        )
        solver_seconds    = perf_counter() - started

        memory = details["long_term_memory"]
        if not memory:
            raise ValueError("Long-term memory is empty.")

        elite     = select_elite_memory     (memory   , top_fraction)
        adjacency = cooccurrence_matrix     (elite    )
        graph     = build_cooccurrence_graph(adjacency)

        best_facilities = {
            facility - 1
            for facility in summary["tspmed_facilities"]
        }

        structure_started = perf_counter      ()
        metrics           = structural_metrics(
            adjacency      ,
            graph          ,
            best_facilities,
            summary["p"]   ,

            cut_restarts=cut_restarts,
            cut_max_iter=cut_max_iter,
            seed        =seed        ,
        )
        finished = perf_counter()

        cost = int(summary["tspmed_cost"])

        row.update(
            n=summary["n"],
            p=summary["p"],

            best_cost  =cost,
            gap_percent=_gap_percent(cost, best_known_cost),

            memory_size              =len(memory      ),
            top_solution_count       =len(elite.costs ),
            top_cost_cutoff          =int(elite.cutoff),
            cooccurrence_edges       =graph.number_of_edges(  ),
            cooccurrence_total_weight=int(adjacency.sum() // 2),

            metaheuristic_runtime_seconds       =solver_seconds,
            structure_extraction_runtime_seconds=finished - structure_started,
            total_pipeline_runtime_seconds      =finished - started          ,

            **metrics,

            status="ok",
        )
    except Exception as exc:
        row["total_pipeline_runtime_seconds"] = perf_counter() - started
        row["error_message"                 ] = f"{type(exc).__name__}: {exc}"

    return row


def save_results(
    rows: list[dict],
    path: Path      ,

    *,

    exclude_columns: tuple[str, ...] = (),
    float_precision: int             = 2 ,
) -> None:
    """Save results with fixed decimal precision and include errors when present"""

    if not rows:
        raise ValueError("At least one benchmark result is required.")

    columns = [
        column
        for column     in rows[0]
        if  column not in exclude_columns
    ]

    if "error" in columns and not any(row.get("error") for row in rows):
        columns.remove("error")

    path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name

        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,

                fieldnames    =columns,
                lineterminator="\n"   ,
            )

            writer.writeheader()

            for row in rows:
                values = {
                    column : (
                        f"{row[column]:.{float_precision}f}"
                        if   isinstance(row[column], float)
                        else row[column]
                    )
                    for column in columns
                }

                writer.writerow(values)

        temporary.replace(path)

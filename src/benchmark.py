"""Benchmark runners, summaries and CSV output for p-median experiments"""

import csv

from pathlib     import Path
from collections import defaultdict
from time        import perf_counter
from statistics  import fmean , pstdev
from dataclasses import asdict, dataclass
from tempfile    import TemporaryDirectory

from .orlibrary import load_instance


def _gap_percent(cost: float | None, reference: int | None) -> float | None:
    if cost is None or reference is None or reference == 0:
        return None

    return 100 * (cost - reference) / reference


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


def benchmark_mip(
    path            : Path,
    best_known_value: int | None,

    *,

    time_limit_seconds: float,
    warm_start        : bool ,
) -> dict:
    """Run the exact MIP for one instance and retain any failure diagnostics"""

    from .mip import solve_pmedian_mip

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
            cost = int(result.objective_value)

            if best_known_value is not None and cost < best_known_value:
                raise ValueError(f"Validated cost {cost} is below the published optimum {best_known_value}.")

            row.objective_value = cost

        row.total_seconds = perf_counter() - started
        row.status        = result.status

    except Exception as exc:
        row.error = f"{type(exc).__name__}: {exc}"

    return asdict(row)


def save_results(
    rows: list[dict],
    path: Path      ,

    *,

    exclude_columns: tuple[str, ...] = ()
) -> None:
    """Save floats to two decimals and include errors when present"""

    if not rows:
        raise ValueError("At least one benchmark result is required.")

    columns = [
        column
        for column in rows[0]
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
                        f"{row[column]:.2f}"
                        if   isinstance(row[column], float)
                        else row[column]
                    )
                    for column in columns
                }

                writer.writerow(values)

        temporary.replace(path)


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


def benchmark_ts(
    path           : Path      ,
    best_known_cost: int | None,

    *,

    restarts: int  ,
    max_iter: int  ,
    factor  : float,
) -> dict:
    """Run multistart tabu search once, retaining diagnostics for failed runs"""

    import pymedian

    row = TsBenchmarkRow(path.stem, best_known_cost)

    started = perf_counter()

    try:
        with path.open() as file:
            row.n, _, row.p = map(int, file.readline().split())

        summary, _ = pymedian.solve_pmedian(
            path,

            restarts      =restarts ,
            max_iter      =max_iter ,
            factor        =factor   ,
            details_format="indices",
        )

        cost = int(summary["tspmed_cost"])

        if best_known_cost is not None and cost < best_known_cost:
            raise ValueError(f"Cost {cost} is below the published optimum {best_known_cost}.")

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

            best = min(
                successful,

                key=lambda row: (row["best_cost"], row["runtime_seconds"])
            )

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

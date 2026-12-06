"""Benchmark runners, summaries and CSV output for p-median experiments"""

import csv

from pathlib     import Path
from statistics  import fmean
from time        import perf_counter
from dataclasses import asdict, dataclass
from tempfile    import TemporaryDirectory

from .orlibrary import load_instance
from .mip       import solve_pmedian_mip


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


def save_results(rows: list[dict], path: Path) -> None:
    """Save elapsed seconds to two decimals and include errors when present"""

    columns = list(rows[0])

    if not any(row["error"] for row in rows):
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
                    column : row[column]
                    for column in columns
                }

                seconds                 = row["total_seconds"]
                values["total_seconds"] = f"{seconds:.2f}" if seconds is not None else None

                writer.writerow(values)

        temporary.replace(path)


def summarize_mip_results(rows: list[dict]) -> dict:
    """Summarize exact MIP runs, including certified and reference optima"""

    solved     = [row                  for row in rows   if row["objective_value" ] is not None]
    referenced = [row                  for row in solved if row["best_known_value"] is not None]
    times      = [row["total_seconds"] for row in rows   if row["total_seconds"   ] is not None]

    gaps = [
        100 * (row["objective_value"] - row["best_known_value"]) / row["best_known_value"]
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

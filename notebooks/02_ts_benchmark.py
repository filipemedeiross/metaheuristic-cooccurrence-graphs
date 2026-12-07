import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Tabu search p-median benchmark")

with app.setup:
    import os
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.orlibrary import load_best_known_costs, select_instances
    from src.benchmark import summarize_ts_results , benchmark_ts    , save_results


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TABU SEARCH BENCHMARK
    """)


@app.cell(hide_code=True)
def _():
    mo.md("""
    Repeated multistart tabu search on OR-Library p-median instances, initialized by xopt k-medoids. The backend uses randomized initialization.

    > **Obs**.: Results are saved to `results/[ts_raw-ts_summary].csv`.
    """)


@app.cell
def _():
    n_runs   = 5
    restarts = 8
    max_iter = 25
    factor   = 0.1

    instance_filter = os.getenv("PMED_INSTANCE_FILTER")
    _limit          = os.getenv("PMED_MAX_INSTANCES"  )

    max_instances = int(_limit) if _limit else None
    return factor, instance_filter, max_instances, max_iter, n_runs, restarts


@app.cell
def _(instance_filter, max_instances, n_runs):
    _directory = root / "instances" / "or"

    paths = select_instances(_directory, instance_filter, max_instances)

    if not paths:
        raise FileNotFoundError(f"No matching instances in {_directory}.")

    references = load_best_known_costs(_directory / "pmedopt.txt")

    mo.md(f"Selected **{len(paths)}** instances with **{n_runs}** executions each.")
    return paths, references


@app.cell
def _(factor, max_iter, n_runs, paths, references, restarts):
    _jobs = [
        _path
        for _path in paths
        for _     in range(n_runs)
    ]

    raw_rows = [
        benchmark_ts(
            _path                     ,
            references.get(_path.name),

            restarts=restarts,
            max_iter=max_iter,
            factor  =factor  ,
        )
        for _path in mo.status.progress_bar(_jobs, title="Running tabu search")
    ]

    summary_rows = summarize_ts_results(raw_rows)

    save_results(raw_rows    , root / "results" / "ts_raw.csv"    , exclude_columns=("error",))
    save_results(summary_rows, root / "results" / "ts_summary.csv")
    return raw_rows, summary_rows


@app.cell(hide_code=True)
def _(summary_rows):
    mo.vstack([
        mo.md("""## SUMMARY"""),

        mo.ui.table(
            summary_rows,

            selection=None,
            page_size=10  ,

            format_mapping={
                _column: "{:.2f}"
                for _column in (
                    "mean_cost"           ,
                    "mean_runtime_seconds",
                    "mean_memory_size"    ,
                    "std_cost"            ,
                    "std_runtime_seconds" ,
                    "best_runtime_seconds",
                    "best_gap_percent"    ,
                    "mean_gap_percent"    ,
                )
            },
        ),
    ])


@app.cell
def _(raw_rows):
    mo.vstack([
        mo.md("## RAW EXECUTIONS"),

        mo.ui.table(
            raw_rows,

            selection=None,
            page_size=10  ,

            visible_columns=[
                _column
                for _column in raw_rows[0]
                if  _column != "error"
            ],
            format_mapping ={
                "runtime_seconds" : "{:.2f}",
                "gap_percent"     : "{:.2f}",
            },
        ),
    ])


if __name__ == "__main__":
    app.run()

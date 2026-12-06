import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Exact p-median benchmark")

with app.setup:
    import os
    import sys

    from pathlib import Path
    from math    import isfinite

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.orlibrary import load_best_known_costs, select_instances
    from src.benchmark import summarize_mip_results, benchmark_mip   , save_results


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # EXACT p-MEDIAN BENCHMARK
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    HiGHS selects $p$ facilities to minimize the sum of shortest-path distances from each vertex to its nearest open facility. When available, xopt supplies a randomized k-medoids start. Each reported solution is checked against its facilities and compared with the published OR-Library optimum.
    """)


@app.cell
def _():
    time_limit_seconds = float(os.getenv("PMED_TIME_LIMIT_SECONDS") or 180)

    instance_filter = os.getenv("PMED_INSTANCE_FILTER")
    _limit          = os.getenv("PMED_MAX_INSTANCES"  )

    max_instances = int(_limit) if _limit else None
    warm_start    = True
    return instance_filter, max_instances, time_limit_seconds, warm_start


@app.cell
def _(instance_filter, max_instances, time_limit_seconds):
    _directory = root / "instances" / "or"

    paths = select_instances(_directory, instance_filter, max_instances)

    if not paths:
        raise FileNotFoundError(
            f"No matching instances in {_directory}. Check the filter or download the data."
        )

    references = load_best_known_costs(_directory / "pmedopt.txt")

    _notes    = [f"Selected **{len(paths)}** instances with a **{time_limit_seconds:g} s** solve limit each."]
    _missing  = [name      for name in references if not (_directory / name).is_file()]
    _unlisted = [path.name for path in paths      if path.name not in references      ]

    if _missing:
        _notes.append(f"Missing instance files include {', '.join(_missing)}.")

    if _unlisted:
        _notes.append(f"No optimum is listed for {', '.join(_unlisted)}."     )

    mo.md("\n\n".join(_notes))
    return paths, references


@app.cell
def _(paths, references, time_limit_seconds, warm_start):
    rows = [
        benchmark_mip(
            _path                     ,
            references.get(_path.name),

            time_limit_seconds=time_limit_seconds,
            warm_start        =warm_start        ,
        )
        for _path in mo.status.progress_bar(paths, title="Solving instances")
    ]

    save_results(rows, root / "results" / "mip_exact.csv")
    return (rows,)


@app.cell(hide_code=True)
def _(rows):
    mo.vstack([
        mo.md("## RESULTS"),

        mo.ui.table([summarize_mip_results(rows)], selection=None),
        mo.ui.table(
            rows,

            selection=None,
            page_size=10  ,

            visible_columns=[
                "instance"        ,
                "status"          ,
                "warm_start_cost" ,
                "objective_value" ,
                "best_known_value",
                "total_seconds"   ,
            ],
            format_mapping={
                "total_seconds" : "{:.2f}",
            },
        ),
    ])


if __name__ == "__main__":
    app.run()

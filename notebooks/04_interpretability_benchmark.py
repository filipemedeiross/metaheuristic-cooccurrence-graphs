import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="Structural Interpretability Benchmark",
)

with app.setup:
    import os
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.benchmark import benchmark_interpretability, save_results
    from src.orlibrary import load_best_known_costs     , select_instances


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # STRUCTURAL INTERPRETABILITY BENCHMARK
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Run multistart tabu search on each OR-Library p-median instance. Keep the lowest-cost `ceil(memory size × top fraction)` solutions from its long-term memory. Each edge counts retained solutions that select both facilities.

    > **Obs**.: Save the benchmark to `results/interpretability_benchmark.csv`.
    """)


@app.cell
def _():
    parameters = {
        "restarts" : 8  ,
        "max_iter" : 25 ,
        "factor"   : 1.0,

        "top_fraction" : 0.10,
        "cut_restarts" : 10  ,
        "cut_max_iter" : 1000,
        "seed"         : 42  ,
    }
    return (parameters,)


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "Metric definitions" : mo.md("""
        - **Communities** use weighted greedy modularity. Coverage is the fraction of edge weight within communities. Concentration sums the squared shares of best-solution facilities across communities. Purity is the fraction of non-singleton communities that contain a best-solution facility.
        - **Max-p-Cut** reports the fraction of weight between groups and the fraction of best-solution facility pairs assigned to different groups.
        - **Highest k-core** reports the fraction of all facilities in the core, along with recall and precision against the best solution.
        - **Densest subgraph** reports mean internal weighted degree, the fraction of graph edges retained, and recall against the best solution. IoU measures its node overlap with the highest k-core.
        """),
    })


@app.cell
def _():
    _directory = root / "instances" / "or"

    paths = select_instances(_directory)

    if not paths:
        raise FileNotFoundError(f"No matching instances in {_directory}.")

    references = load_best_known_costs(_directory / "pmedopt.txt")

    results_path = root / "results" / "interpretability_benchmark.csv"
    return paths, references, results_path


@app.cell
def _(parameters, paths, references):
    rows = [
        benchmark_interpretability(
            path                     ,
            references.get(path.name),

            **parameters,
        )
        for path in mo.status.progress_bar(paths, title="Running structural benchmark")
    ]
    return (rows,)


@app.cell(hide_code=True)
def _(results_path, rows):
    _successful = sum(row["status"] == "ok" for row in rows)

    _hidden = ("status", "error_message") if _successful == len(rows) else ()

    save_results(
        rows        ,
        results_path,

        exclude_columns=_hidden,
        float_precision=3      ,
    )

    _columns = [
        column
        for column     in rows[0]
        if  column not in _hidden
    ]

    mo.vstack([
        mo.md(f"**{_successful}/{len(rows)} successful.** Saved `{results_path.name}`."),

        mo.ui.table(
            rows,

            selection      =None    ,
            page_size      =10      ,
            visible_columns=_columns,
            format_mapping ={
                column: "{:.3f}"
                for column in _columns
                if  any(isinstance(row[column], float) for row in rows)
            },
        ),
    ])


if __name__ == "__main__":
    app.run()

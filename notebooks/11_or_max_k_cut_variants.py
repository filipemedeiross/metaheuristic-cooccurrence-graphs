import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="OR-Library Max-k-Cut variants")

with app.setup:
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.reopt_notebook     import result_tables
    from src.orlibrary          import select_instances, load_best_known_costs
    from src.max_k_cut_variants import benchmark_case  , prepare_experiment   , save_experiment


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # OR-LIBRARY · MAX-k-CUT AFTER FACILITY REMOVAL
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Use the original $p$ and shortest-path distances of each of the 40 instances. Check the reference cost against `pmedopt.txt` and solve a MIP if tabu search misses the optimum. Sample three removals per optimum (seed 42), fixing the other $p-1$ facilities.

    Classify the cheapest 10% of the original search memory once. A connected swap graph is **UNNECESSARY**. Test the removed facility's group on the original elite and after MST or pairwise completion. Random and nearest controls match the original group's eligible candidate count. Each trajectory method has two independent guards.

    - **Range** uses the best original component if a new solution exceeds the full memory's maximum cost.
    - **Voronoi** uses the trajectory for **WORK** and the original elite for **UNNECESSARY** and **NOT WORK**.
    """)


@app.cell
def _():
    _directory = root / "instances" / "or"

    paths  = select_instances     (_directory)
    optima = load_best_known_costs(_directory / "pmedopt.txt")
    return optima, paths


@app.cell
def _(optima, paths):
    rows = []

    for _path in mo.status.progress_bar(paths, title="OR-Library facility removals"):
        _case = prepare_experiment(
            _path             ,
            optima[_path.name],
        )

        rows.extend(benchmark_case(_case))
    return (rows,)


@app.cell
def _(rows):
    aggregate, by_group = save_experiment(rows, root / "results" / "or_max_k_cut_variants")

    result_tables(
        rows     ,
        aggregate,
        by_group ,
    )


if __name__ == "__main__":
    app.run()

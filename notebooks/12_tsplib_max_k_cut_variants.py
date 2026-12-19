import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="TSPLIB Max-k-Cut variants")

with app.setup:
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.reopt_notebook     import result_tables
    from src.tsplib             import select_geometric_instances
    from src.max_k_cut_variants import benchmark_case, prepare_experiment, save_experiment


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TSPLIB · MAX-k-CUT AFTER FACILITY REMOVAL
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Use the 44 geometric instances from notebook 10 with $n \leq 300$ and $p = 5$. Evaluate solutions with direct TSPLIB distances. Sample three distinct facilities from the best tabu search solution (seed 42). Remove one per scenario and keep the other four fixed.

    Classify the cheapest 10% of the original search memory once. A connected swap graph is **UNNECESSARY**. Test the removed facility's group on the original elite and after MST or pairwise completion. Random and nearest controls match the original group's eligible candidate count.

    Each trajectory method has two independent guards.

    - **Range** uses the best original component if a new solution exceeds the full memory's maximum cost.
    - **Voronoi** uses the trajectory for **WORK** and the original elite for **UNNECESSARY** and **NOT WORK**.
    """)


@app.cell
def _():
    paths = select_geometric_instances(root / "instances" / "tsplib", max_dimension=300)
    return (paths,)


@app.cell
def _(paths):
    rows = []

    for _path in mo.status.progress_bar(paths, title="TSPLIB facility removals"):
        _case = prepare_experiment(_path)

        rows.extend(benchmark_case(_case))
    return (rows,)


@app.cell
def _(rows):
    aggregate, by_group = save_experiment(rows, root / "results" / "tsplib_max_k_cut_variants")

    result_tables(
        rows     ,
        aggregate,
        by_group ,
    )


if __name__ == "__main__":
    app.run()

import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="TSPLIB Geometric P-Median Interpretability",
)

with app.setup:
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.max_k_cut_variants import prepare_experiment
    from src.geographic_plots   import plot_geographic_summary
    from src.tsplib             import geographic_benchmark_instances


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TSPLIB GEOMETRIC p-MEDIAN INTERPRETABILITY
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    These maps cover the TSPLIB `GEO` instances with $n \leq 300$ recorded in both notebooks 08 and 12, excluding `burma14`. Each run opens five facilities and evaluates assignments with direct TSPLIB distances.

    Each location connects to its nearest open facility. Rings mark those same facilities in the three views of the co-occurrence graph built from the cheapest 5% of search memory.

    - **Max-k-Cut** colors the five groups found by local search. Gray locations are absent from the elite.
    - **Densest subgraph** highlights in orange the nodes retained by greedy peeling. Density is the internal edge weight per retained node.
    - **Core number** colors each node by the largest $k$ for which it belongs to the unweighted $k$-core. Isolated nodes have core number zero.
    """)


@app.cell
def _():
    paths = [
        path
        for path in geographic_benchmark_instances(root)
        if  path.stem != "burma14"
    ]

    mo.stop(not paths, mo.md("No local GEO instances match the two benchmark results."))
    return (paths,)


@app.cell
def _(paths):
    cases = [
        prepare_experiment(
            path,

            top_fraction=0.05,
            factor      =2.0 ,
        )
        for path in mo.status.progress_bar(paths, title="Solving geographic p-median instances")
    ]
    return (cases,)


@app.cell
def _(cases):
    _directory = root / "docs"

    _directory.mkdir(exist_ok=True)

    _figures = {}
    for _case in cases:
        _figure = plot_geographic_summary(_case)

        _figure.savefig(
            _directory / f"{_case.name}_geometric_interpretability.png",

            dpi        =160    ,
            bbox_inches="tight",
        )

        _figures[_case.name] = _figure

    mo.ui.tabs(_figures)


if __name__ == "__main__":
    app.run()

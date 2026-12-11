import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="TSPLIB Perturbed Instance Reoptimization",
)

with app.setup:
    import os
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.or_reopt_experiment import (
        aggregate_reoptimization   ,
        benchmark_reoptimization   ,
        save_reoptimization_results,
    )
    from src.reopt_notebook import result_tables       , settings_from_environment
    from src.tsplib         import pmedian_solver_input, select_geometric_instances


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # REOPTIMIZATION OF PERTURBED TSPLIB INSTANCES
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each local geometric TSPLIB instance with \(n \le 300\) becomes a complete graph weighted by its TSPLIB distance rule. The number of facilities is \(\operatorname{round}(\sqrt n)\) bounded by 2 and 5, and by the number of nodes.
    """)


@app.cell
def _():
    settings = settings_from_environment()

    _directory = root / "instances" / "tsplib"

    _limit = os.getenv("REOPT_MAX_INSTANCES")

    paths = select_geometric_instances(
        _directory,

        max_dimension=300,
        pattern      =os.getenv("REOPT_INSTANCE_FILTER")         ,
        limit        =int(_limit) if _limit is not None else None,
    )

    if not paths:
        raise FileNotFoundError(f"No matching geometric TSP instances with n <= 300 in {_directory}.")
    return paths, settings


@app.cell
def _(paths, settings):
    rows = []

    _progress = mo.status.progress_bar(paths, title="Reoptimizing perturbed instances")

    for _offset, _path in enumerate(_progress):
        rows.extend(benchmark_reoptimization(
            _path,

            best_known_cost  =None    ,
            settings         =settings,
            perturbation_seed=settings.seed + _offset,
            prepare_instance =pmedian_solver_input   ,
        ))

    aggregate = aggregate_reoptimization(rows)
    return aggregate, rows


@app.cell(hide_code=True)
def _(aggregate, rows):
    if os.getenv("REOPT_SAVE_RESULTS_CSV", "1") != "0":
        save_reoptimization_results(rows, aggregate, root / "results", prefix="tsplib_reopt_perturbed")

    result_tables(rows, aggregate)


if __name__ == "__main__":
    app.run()

import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="OR-Library Perturbed Instance Reoptimization",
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
        ReoptimizationSettings     ,
        aggregate_reoptimization   ,
        benchmark_reoptimization   ,
        save_reoptimization_results,
    )

    from src.orlibrary import load_best_known_costs, select_instances


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # REOPTIMIZATION OF PERTURBED OR-LIBRARY INSTANCES
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Run tabu search on each original instance and use its elite solution memory to build a co-occurrence graph and rank facilities by selection frequency. Perturb the original edge costs and recompute shortest paths before solving the p-median problem in HiGHS.

    Compare the unrestricted baseline with one facility per Max-p-Cut group, the highest k-core, the densest subgraph, their union, all facilities with positive frequency, and two frequency-ranked pools sized to match the k-core and the densest subgraph. The community variant uses all facilities in the weighted modularity community that contains the most facilities from the best tabu-search solution.
    """)


@app.cell
def _():
    settings = ReoptimizationSettings(
        restarts=int  (os.getenv("REOPT_META_RESTARTS", "8"  )),
        max_iter=int  (os.getenv("REOPT_META_MAX_ITER", "25" )),
        factor  =float(os.getenv("REOPT_META_FACTOR"  , "1.0")),

        top_fraction=float(os.getenv("REOPT_TOP_FRACTION"      , "0.10")),
        cut_restarts=int  (os.getenv("REOPT_MAX_P_CUT_RESTARTS", "10"  )),
        cut_max_iter=int  (os.getenv("REOPT_MAX_P_CUT_MAX_ITER", "1000")),
        seed        =int  (os.getenv("REOPT_GLOBAL_SEED"       , "42"  )),

        perturbation_delta=float(os.getenv("REOPT_PERTURBATION_DELTA", "0.10")),
        affected_fraction =0.10,
        time_limit_seconds=float(os.getenv("REOPT_TIME_LIMIT_SECONDS", "300" )),
    )
    return (settings,)


@app.cell
def _():
    _directory = root / "instances" / "or"

    paths = select_instances(
        _directory,

        pattern=    os.getenv("REOPT_INSTANCE_FILTER"     ),
        limit  =int(os.getenv("REOPT_MAX_INSTANCES", "40")),
    )

    if not paths:
        raise FileNotFoundError(f"No matching instances in {_directory}.")

    references = load_best_known_costs(_directory / "pmedopt.txt")
    return paths, references


@app.cell
def _(paths, references, settings):
    rows = []

    _progress = mo.status.progress_bar(paths, title="Reoptimizing perturbed instances")

    for _offset, _path in enumerate(_progress):
        rows.extend(benchmark_reoptimization(
            _path                     ,
            references.get(_path.name),

            settings         =settings               ,
            perturbation_seed=settings.seed + _offset,
        ))

    aggregate = aggregate_reoptimization(rows)
    return aggregate, rows


@app.cell(hide_code=True)
def _(aggregate, rows):
    if os.getenv("REOPT_SAVE_RESULTS_CSV", "1") != "0":
        save_reoptimization_results(rows, aggregate, root / "results")

    _tables = {}
    for _label, _data in (
        ("By variant"             , aggregate),
        ("By instance and variant", rows     ),
    ):
        _columns = list(_data[0])

        if "error_message" in _columns and not any(row["error_message"] for row in _data):
            _columns.remove("error_message")

        _tables[_label] = mo.ui.table(
            _data,

            selection      =None    ,
            page_size      =10      ,
            visible_columns=_columns,
            format_mapping ={
                column: "{:.3f}"
                for column in _columns
                if  any(isinstance(row[column], float) for row in _data)
            },
        )

    mo.ui.tabs(_tables)


if __name__ == "__main__":
    app.run()

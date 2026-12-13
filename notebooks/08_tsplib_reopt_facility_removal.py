import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="TSPLIB Facility Removal Reoptimization",
)

with app.setup:
    import os
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.facility_removal import run_facility_removal
    from src.reopt_experiment import save_reoptimization_results
    from src.reopt_notebook   import facility_removal_settings_from_environment, result_tables
    from src.tsplib           import select_geometric_instances                , pmedian_solver_input


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # FACILITY REMOVAL REOPTIMIZATION ON TSPLIB
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Convert each local geometric TSPLIB instance with \(n \le 300\) to a complete graph using its TSPLIB edge weights. Solve the original p-median problem on shortest-path distances with \(p=5\), using tabu search as a warm start and its elite memory for the co-occurrence graph.

    Remove one facility from the sorted optimal solution and keep the other four fixed. Compare all available replacements with the highest k-core, the densest subgraph, their union, and the removed facility's Max-p-Cut group. The community variant uses the weighted modularity community containing the most fixed facilities.
    """)


@app.cell
def _():
    settings = facility_removal_settings_from_environment()

    _directory = root / "instances" / "tsplib"

    _limit = os.getenv("FACREM_MAX_INSTANCES")

    paths = select_geometric_instances(
        _directory,

        max_dimension=300,
        pattern      =os.getenv("FACREM_INSTANCE_FILTER")        ,
        limit        =int(_limit) if _limit is not None else None,
    )

    if not paths:
        raise FileNotFoundError(f"No matching geometric TSP instances with n <= 300 in {_directory}.")
    return paths, settings


@app.cell
def _(paths, settings):
    rows, aggregate = run_facility_removal(
        mo.status.progress_bar(paths, title="Reoptimizing after facility removal"),

        settings        =settings            ,
        prepare_instance=pmedian_solver_input,
    )
    return aggregate, rows


@app.cell(hide_code=True)
def _(aggregate, rows):
    if os.getenv("FACREM_SAVE_RESULTS_CSV", "1") != "0":
        save_reoptimization_results(
            rows            ,
            aggregate       ,
            root / "results",

            prefix             ="tsplib_reopt_facility_removal",
            raw_exclude_columns=(
                "replacement_candidates"       ,
                "fixed_facilities"             ,
                "metaheuristic_best_facilities",
                "candidate_facility_count"     ,
                "removed_facility"             ,
                "replacement_facility"         ,
                "removed_facility_position"    ,
                "total_variant_seconds"        ,
            ),
            aggregate_exclude_columns=("mean_full_pipeline_seconds",),
        )

    result_tables(rows, aggregate)


if __name__ == "__main__":
    app.run()

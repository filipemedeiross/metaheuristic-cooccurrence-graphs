import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="OR-Library Facility Removal Reoptimization",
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
    from src.orlibrary        import load_best_known_costs                     , select_instances


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # FACILITY REMOVAL REOPTIMIZATION ON OR-LIBRARY
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Solve the original p-median problem on shortest-path distances for all 40 OR-Library instances. Use the best tabu-search solution as a warm start and its elite memory to build the weighted co-occurrence graph.

    Remove one facility from the sorted optimal solution and keep the other \(p-1\) fixed. Compare all available replacements with the highest k-core, the densest subgraph, their union, and the removed facility's max-p-cut group. The community variant uses the weighted modularity community containing the most fixed facilities.
    """)


@app.cell
def _():
    settings = facility_removal_settings_from_environment()

    _directory = root / "instances" / "or"

    paths = select_instances(
        _directory,

        pattern=    os.getenv("FACREM_INSTANCE_FILTER"       ),
        limit  =int(os.getenv("FACREM_MAX_INSTANCES"  , "40")),
    )

    if not paths:
        raise FileNotFoundError(f"No matching instances in {_directory}.")

    references = load_best_known_costs(_directory / "pmedopt.txt")
    return paths, references, settings


@app.cell
def _(paths, references, settings):
    rows, aggregate = run_facility_removal(
        mo.status.progress_bar(paths, title="Reoptimizing after facility removal"),

        settings  =settings  ,
        references=references,
    )
    return aggregate, rows


@app.cell(hide_code=True)
def _(aggregate, rows):
    if os.getenv("FACREM_SAVE_RESULTS_CSV", "1") != "0":
        save_reoptimization_results(
            rows            ,
            aggregate       ,
            root / "results",

            prefix             ="or_reopt_facility_removal",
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

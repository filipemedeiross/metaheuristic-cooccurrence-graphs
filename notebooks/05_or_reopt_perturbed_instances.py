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


    from src.orlibrary        import select_instances  , load_best_known_costs
    from src.reopt_notebook   import result_tables     , settings_from_environment
    from src.reopt_experiment import run_reoptimization, save_reoptimization_results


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
    settings = settings_from_environment()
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
    _progress = mo.status.progress_bar(paths, title="Reoptimizing perturbed instances")

    rows, aggregate = run_reoptimization(
        _progress,

        settings  =settings  ,
        references=references,
    )
    return aggregate, rows


@app.cell(hide_code=True)
def _(aggregate, rows):
    if os.getenv("REOPT_SAVE_RESULTS_CSV", "1") != "0":
        save_reoptimization_results(rows, aggregate, root / "results", prefix="or_reopt_perturbed")

    result_tables(rows, aggregate)


if __name__ == "__main__":
    app.run()

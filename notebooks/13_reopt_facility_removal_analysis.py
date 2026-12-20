import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="TSPLIB Facility Removal Analysis")

with app.setup:
    import os
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from pymedian.encoding import to_one_based

    from src.tsplib                 import select_geometric_instances
    from src.facility_removal_plots import plot_reference , plot_variants     , removal_rows
    from src.max_k_cut_variants     import memory_variants, prepare_experiment, reoptimize_removal


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # TSPLIB · FACILITY REMOVAL ANALYSIS
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This notebook runs tabu search for that instance only and keeps the results in memory. The reference and pools can vary between runs. Changing the removal position reuses the same search and Max-k-Cut partitions.

    > Positions start at **0** in the sorted reference. Facility IDs start at **1**.
    """)


@app.cell
def _():
    _paths = select_geometric_instances(root / "instances" / "tsplib", max_dimension=300)

    instance = mo.ui.dropdown(
        {
            path.stem : path
            for path in _paths
        },

        value     =os.getenv("FACREM_TSPLIB_PLOT_INSTANCE", "kroB200"),
        searchable=True      ,
        label     ="Instance",
    )

    instance
    return (instance,)


@app.cell
def _(instance):
    case              = prepare_experiment(instance.value)
    group, _, _, cuts = memory_variants   (case          )
    return case, cuts, group


@app.cell
def _(case):
    removal = mo.ui.slider(
        start=0                      ,
        stop =len(case.reference) - 1,

        value     =int(os.getenv("FACREM_TSPLIB_PLOT_FACILITY_INDEX_X", "2")),
        show_value=True              ,
        label     ="Removal position",
    )

    removal
    return (removal,)


@app.cell
def _(case, cuts, removal):
    position = removal.value

    results = reoptimize_removal(
        case    ,
        cuts    ,
        position,
    )
    return position, results


@app.cell
def _():
    line_limit = int(os.getenv("FACREM_TSPLIB_PLOT_LINE_MAX", "900"))
    return (line_limit,)


@app.cell(hide_code=True)
def _(case, group, line_limit, position):
    mo.vstack([
        mo.md(f"""
        ## TABU SEARCH REFERENCE

        **{case.name}** · {len(case.distances)} nodes · {len(case.elite.matrix)} elite solutions · Trajectory class **{group}**

        """),

        plot_reference(case, position, line_limit),
    ])


@app.cell(hide_code=True)
def _(position, results):
    mo.vstack([
        mo.md("""
        ## REPLACEMENT COMPARISON

        Each variant chooses the least expensive candidate using direct TSPLIB distances.
        The random and nearest controls match the original Max-k-Cut pool size.
        """),

        mo.ui.table(
            removal_rows(
                results ,
                position,
            ),

            selection =None ,
            pagination=False,
        ),
    ])


@app.cell
def _(case, position, results):
    plot_variants(case, position, results, pools=True)


@app.cell
def _(case, line_limit, position, results):
    plot_variants(case, position, results, line_limit=line_limit)


if __name__ == "__main__":
    app.run()

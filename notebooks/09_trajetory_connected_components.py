import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="Swap Trajectories and Connected Components",
)

with app.setup:
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src import trajectory_plots as plots

    from pymedian.encoding   import to_one_based
    from src     .trajectory import analyze_trajectories, connectivity_rows, cost_outliers, trajectory_rows


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # SWAP TRAJECTORIES AND CONNECTED COMPONENTS
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A solution swap graph joins two p-median solutions when they differ by one facility. To connect the retained memory, choose the closest pair between each pair of components and build a minimum spanning tree on those distances. Follow each tree link by taking the cheapest swap that moves toward its target. Keep the intermediate solutions in memory.

    Max-p-cut partitions the facility co-occurrence graph, where the edge weight counts how often two facilities appear together. The comparisons show how connecting the solution memory changes this partition and the range of costs.

    > **Obs**.: Facility and solution IDs start at 1 throughout the report.
    """)


@app.cell
def _():
    instances = root / "instances" / "tsplib"

    settings = {
        "p"        : 5  ,
        "restarts" : 10 ,
        "max_iter" : 30 ,
        "factor"   : 2.0,

        "top_fraction" : 0.05,
        "cut_restarts" : 40  ,
        "cut_max_iter" : 2000,
        "seed"         : 42  ,
    }

    groups = {
        "Not necessary" : ("a280"   , "ali535", "att48"  , "att532"),
        "Works"         : ("kroB200", "lin105", "rd100"  , "u574"  ),
        "Does not work" : ("pr136"  , "rat195", "bier127", "pr226" ),
    }
    return groups, instances, settings


@app.cell
def _(instances, settings):
    fixed_facilities   = (
        (10, 48, 23, 9,  6),
        (10,  5, 11, 1,  6),
        (10,  5, 11, 1, 28),
    )

    induced_facilities = (1, 5, 11, 9, 23, 48)

    fixed = analyze_trajectories(
        instances / "att48.tsp",

        fixed_solutions=[
            tuple(n - 1 for n in s)
            for s in fixed_facilities
        ],

        **settings,
    )
    return fixed, induced_facilities


@app.cell(hide_code=True)
def _(fixed):
    mo.vstack([
        mo.md("""
        ## FIXED SOLUTIONS ON att48

        The example starts with three fixed solutions. S2 and S3 differ by one swap, while S1 is isolated.
        """),

        mo.ui.table([
            {
                "Solution" : f"S{index + 1}",

                "Facilities" : to_one_based(solution          ),
                "Cost"       : int         (fixed.costs[index]),
                "Origin"     : "Original" if index < fixed.completion.original_count else "Trajectory",
            }
            for index, solution in enumerate(fixed.completion.solutions)
        ], selection=None),
    ])


@app.cell
def _(fixed):
    mo.vstack([
        plots.plot_fixed_solutions(fixed),
    ])


@app.cell
def _(fixed):
    mo.vstack([
        plots.plot_facility_graph(fixed),
    ])


@app.cell(hide_code=True)
def _(fixed):
    mo.vstack([
        mo.md("""
        ### CONNECTING THE EXAMPLE

        The trajectory table shows the bridge from S1 to S2.
        """),

        mo.ui.table(trajectory_rows(fixed), selection=None),
    ])


@app.cell
def _(fixed):
    mo.vstack([
        plots.plot_swap_graph(fixed),
    ])


@app.cell
def _(fixed, induced_facilities):
    mo.vstack([
        plots.plot_induced_comparison(fixed , tuple(node - 1 for node in induced_facilities)),
    ])


@app.cell
def _(fixed):
    mo.vstack([
        plots.plot_partition_comparison(fixed),
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## TSPLIB EXPERIMENTS
    """)


@app.cell(hide_code=True)
def _(settings):
    mo.md(f"""
    The solver builds a long-term memory with tabu search at p = {settings['p']}. The experiment ranks solutions by direct TSPLIB assignment cost and retains the cheapest {settings['top_fraction']:.0%}. It then compares this elite memory with the memory augmented by swap trajectories.

    > **Obs 01**.: For GEO instances, the shared TSPLIB parser truncates signed degrees before converting the minutes.

    > **Obs 02**.: Tabu search uses internal randomness, so the observed connectivity and costs can vary between exports.
    """)


@app.cell
def _(groups, instances, settings):
    analyses = {
        name : analyze_trajectories(instances / f"{name}.tsp", **settings)
        for name in mo.status.progress_bar(
            [
                name
                for names in groups.values()
                for name  in names
            ],
            title="Analyzing TSPLIB instances",
        )
    }

    connectivity = {
        name : connectivity_rows(analysis)
        for name, analysis in analyses.items()
    }
    return analyses, connectivity


@app.cell(hide_code=True)
def _(analyses, connectivity, groups):
    _rows = []

    for _group, _names in groups.items():
        for _name in _names:
            _analysis = analyses    [_name]
            _before   = connectivity[_name][0]

            _original_count = _analysis.completion.original_count

            _rows.append({
                "Group"    : _group,
                "Instance" : _name ,

                "Nodes"      : len(_analysis.coordinates  ),
                "Facilities" : len(_analysis.original.best),

                "Original solutions"  : _original_count      ,
                "Solutions added"     : len(_analysis.costs) - _original_count,
                "Original components" : _before["Components"],
            })

    mo.ui.table(_rows, selection=None, pagination=False)


@app.cell(hide_code=True)
def _(analyses, connectivity, groups):
    _sections = []

    for _group, _names in groups.items():
        _panels = {}

        for _name in _names:
            _analysis = analyses[_name]

            _panels[_name] = mo.vstack([
                mo.ui.table(connectivity[_name], selection=None),

                plots.plot_partition_comparison(_analysis),
            ])

        _sections.extend([
            mo.md(f"### {_group.upper()}"),

            plots.plot_costs([analyses[_name] for _name in _names], normalized=True),
            mo   .accordion (_panels),
        ])


    mo.vstack(_sections)


@app.cell
def _(analyses):
    mo.vstack([
        mo.md("### SOLUTION MAPS FOR bier127"),

        mo.accordion(
            {
                "View the completed memory" : plots.plot_completed_solutions(analyses["bier127"])
            }
        ),
    ])


@app.cell(hide_code=True)
def _(analyses, groups):
    _summary = []
    _gaps    = []

    for _group in ("Works", "Does not work"):
        for _name in groups[_group]:
            _analysis = analyses[_name]

            _keys = {
                "Group"    : _group,
                "Instance" : _name ,
            }

            _summary.append(
                {
                    **_keys,

                    **cost_outliers(_analysis),
                }
            )

            _original  = int(_analysis.original_costs.max())
            _completed = int(_analysis.costs         .max())
            _change    = 100 * (_completed - _original) / _original

            _gaps.append({
                **_keys,

                "Original max cost"  : _original ,
                "Completed max cost" : _completed,

                "Increase (%)" : round(_change, 4),
            })

    mo.vstack([
        mo.md("""
        ## COST IMPACT

        Outliers fall beyond the 1.5 IQR fences in the completed memory.
        """),
        mo.ui.table(_summary, selection=None),

        mo.md      ("### INCREASE IN THE HIGHEST RETAINED COST"),
        mo.ui.table(_gaps, selection=None),
    ])


if __name__ == "__main__":
    app.run()

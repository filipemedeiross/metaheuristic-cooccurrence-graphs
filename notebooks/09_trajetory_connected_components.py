import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="Swap Trajectories and Connected Components",
)

with app.setup:
    import sys

    from pathlib    import Path
    from statistics import mean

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

    Max-p-Cut partitions the facility co-occurrence graph, where the edge weight counts how often two facilities appear together. The comparisons show how connecting the solution memory changes this partition and the range of costs. Facility and solution IDs start at 1 throughout the report.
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
            tuple(
                node - 1
                for node in solution
            )
            for solution in fixed_facilities
        ],

        **settings,
    )
    return fixed, induced_facilities


@app.cell(hide_code=True)
def _(fixed):
    mo.vstack([
        mo.md("""
        ## FIXED SOLUTIONS ON att48

        The example starts with three fixed solutions. S2 and S3 differ by one
        swap, while S1 is isolated. Stars mark open facilities on the assignment
        maps. Triangles mark the best solution's facilities on Max-p-Cut maps.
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
        plots.plot_facility_graph (fixed),
    ])


@app.cell(hide_code=True)
def _(fixed):
    mo.vstack([
        mo.md("""
        ### CONNECTING THE EXAMPLE

        The trajectory table shows the bridge from S1 to S2. The induced
        co-occurrence graph tracks the six highlighted facilities before and
        after the intermediate solutions are added.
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
    The solver builds a long-term memory with tabu search at p = {settings['p']}. The experiment ranks solutions by direct TSPLIB assignment cost and retains the cheapest {settings['top_fraction']:.0%}, rounded up. It then compares this elite memory with the memory augmented by swap trajectories. For GEO instances, the shared TSPLIB parser truncates signed degrees before converting the minutes.

    Group labels come from the original experiment. Tabu search uses internal randomness, so the observed connectivity and costs can vary between exports.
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
            _analysis       = analyses    [_name]
            _before, _after = connectivity[_name]

            _rows.append({
                "Group"    : _group,
                "Instance" : _name ,

                "Nodes"      : len(_analysis.coordinates  ),
                "Facilities" : len(_analysis.original.best),

                "Best original cost"   : _before["Min cost"  ],
                "Original solutions"   : _before["Solutions" ],
                "Solutions added"      : _after ["Solutions" ] - _before["Solutions"],
                "Original components"  : _before["Components"],
                "Completed components" : _after ["Components"],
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
                plots.plot_costs([_analysis]),
            ])

        _sections.extend([
            mo.md(f"### {_group}"),
            plots.plot_costs([analyses[_name] for _name in _names], normalized=True),
            mo.accordion(_panels),
        ])

    _sections.extend([
        mo.md("### Solution maps for bier127"),
        mo.accordion({"View the completed memory": plots.plot_completed_solutions(analyses["bier127"])}),
    ])
    mo.vstack(_sections)


@app.cell(hide_code=True)
def _(analyses, groups):
    _summary, _outside, _gaps, _group_gaps = [], [], [], []
    for _group in ("Works", "Does not work"):
        _changes = []
        for _name in groups[_group]:
            _analysis = analyses[_name]
            _keys = {"Group": _group, "Instance": _name}
            _stats, _outliers = cost_outliers(_analysis)
            _summary.append({**_keys, **_stats})
            _outside.extend({**_keys, **row} for row in _outliers if not row["Within full range"])
            _original = int(_analysis.original_costs.max())
            _completed = int(_analysis.costs.max())
            _change = 100 * (_completed - _original) / _original
            _changes.append(_change)
            _gaps.append({
                **_keys, "Original max cost": _original, "Completed max cost": _completed,
                "Increase (%)": round(_change, 4),
            })
        _group_gaps.append({
            "Group": _group, "Mean increase (%)": round(mean(_changes), 4),
            "Min increase (%)": round(min(_changes), 4), "Max increase (%)": round(max(_changes), 4),
        })

    mo.vstack([
        mo.md("""
        ## Cost impact

        For the two groups that study trajectory completion, outliers fall
        beyond the 1.5 IQR fences in the completed memory. The full solver
        memory provides the comparison range.
        """),
        mo.ui.table(_summary, selection=None),
        mo.md("### Outliers outside the full memory range"),
        mo.ui.table(_outside, selection=None, pagination=False)
        if _outside else mo.md("All outliers fall within the full memory range."),
        mo.md("### Increase in the highest retained cost"),
        mo.ui.table(_gaps, selection=None),
        mo.ui.table(_group_gaps, selection=None),
    ])


if __name__ == "__main__":
    app.run()

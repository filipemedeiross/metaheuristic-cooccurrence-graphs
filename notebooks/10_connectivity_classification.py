import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="Voronoi connectivity classification")

with app.setup:
    import sys

    from pathlib import Path

    import numpy  as np
    import marimo as mo

    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from pymedian import solve_pmedian

    from src.cooccurrence import select_elite_memory
    from src.orlibrary    import load_instance      , select_instances
    from src.voronoi      import minimum_cover      , voronoi_coverage
    from src.tsplib       import load_geometric_data, pmedian_solver_input, select_geometric_instances


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # VORONOI CLASSIFICATION OF ELITE SOLUTIONS
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each elite solution defines a partition with $p$ regions. It covers another solution if its p facilities can occupy distinct nearest regions, allowing ties. **K** is the minimum number of these partitions covering the original elite. **WORK** means K = 1 and **NOT WORK** means K > 1.

    We keep the cheapest 10% of the tabu search memory using direct TSPLIB distances and OR-Library shortest paths. TSPLIB uses p = 5. Each run uses one stochastic search per instance and adds no swap paths.
    """)


@app.cell
def _():
    settings = dict(
        top_fraction=0.10,
        restarts    =  10,
        max_iter    =  30,
        factor      =0.5 ,
    )

    tsplib = root / "instances" / "tsplib"

    known = {
        "unnecessary" : ("a280"   , "ali535", "att48"  , "att532"),
        "WORK"        : ("kroB200", "lin105", "rd100"  , "u574"  ),
        "NOT WORK"    : ("pr136"  , "rat195", "bier127", "pr226" ),
    }
    return known, settings, tsplib


@app.function
def classify(path, *, top_fraction, **solver_options):
    if path.suffix == ".tsp":
        p = 5

        coordinates, distances = load_geometric_data(path)

        with pmedian_solver_input(path, p, weights=distances) as solver_path:
            _, details = solve_pmedian(solver_path, **solver_options)
    else:
        instance = load_instance(path, warm_start=False)

        p           = instance.p
        coordinates = None
        distances   = instance.distances.astype(int)

        _, details = solve_pmedian(path, **solver_options)

    memory = details["long_term_memory"]
    if not memory:
        raise ValueError(f"Empty tabu search memory for {path.stem}.")

    for record in memory:
        selected = np.flatnonzero(record["facilities"])

        record["cost"] = distances[:, selected].min(axis=1).sum()

    elite      = select_elite_memory(memory  , top_fraction)
    coverage   = voronoi_coverage   (elite   , distances   )
    references = minimum_cover      (coverage)

    row = {
        "Instance" : path.stem     ,
        "n"        : len(distances),
        "p"        : p             ,

        "Elite" : len(coverage),

        "Best coverage (%)" : round(100 * float(coverage.mean(axis=1).max()), 2),
        "K"                 : len  (references                                 ),
        "Class"             : "WORK" if len(references) == 1 else "NOT WORK"    ,
    }

    maps = [
        (
            i,

            np.flatnonzero(elite.matrix[i]),
                               coverage[i] ,
        )
        for i in references
    ]

    return row, (coordinates, maps)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## TWELVE TSPLIB REFERENCE CASES
    """)


@app.cell(hide_code=True)
def _():
    mo.md("""
    The historical *unnecessary* label meant the swap graph was already connected. We report K for those cases and compare labels only for the eight historical WORK and NOT WORK cases.
    """)


@app.cell
def _(known, settings, tsplib):
    prior = {
        name : group
        for group, names in known.items()
        for        name  in names
    }

    references = {
        name : classify(
            tsplib / f"{name}.tsp",

            **settings,
        )
        for name in mo.status.progress_bar(list(prior), title="Reference cases")
    }
    return prior, references


@app.cell(hide_code=True)
def _(prior, references):
    _checks = [
        {
            **row,

            "Historical" : prior[name],
            "Match"      : (
                "—"
                if    prior[name] == "unnecessary"
                else (
                    "Yes"
                    if   row["Class"] == prior[name]
                    else "No"
                )
            ),
        }
        for name, (row, _) in references.items()
    ]

    _matches = sum(row["Match"] == "Yes" for row in _checks)

    mo.vstack([
        mo.md(f"**{_matches}/8** comparable cases agree with the historical labels."),

        mo.ui.table(_checks, selection=None, pagination=False),
    ])


@app.function
def plot_case(row, data):
    points, maps = data

    colors = ListedColormap(
        [
            "#2874b2",
            "#d66a18",
            "#168374",
            "#8656ae",
            "#ad3e64",
        ]
    )

    fig = Figure(
        figsize=(4.6 * len(maps), 4.6),
        layout ="constrained"         ,
    )

    fig.suptitle(f"{row['Instance']} · {row['Class']} · K = {row['K']}", weight="bold")

    axes = fig.subplots(
        2        ,
        len(maps),

        squeeze      =False  ,
        height_ratios=[12, 1],
    )

    pad  = np.     ptp(points   , axis=0)              .max() * 0.05
    x, y = np.linspace(points.min(axis=0) - pad, points.max(axis=0) + pad, 300).T

    grid = np.stack(np.meshgrid(x, y), axis=-1)

    for (ax, strip), (i, facilities, covered) in zip(axes.T, maps):
        centers = points[facilities]

        regions = ((grid[:, :, None] - centers) ** 2).sum(axis=-1).argmin(axis=-1)

        ax.pcolormesh(
            x      ,
            y      ,
            regions,

            cmap   =colors   ,
            alpha  =0.22     ,
            shading="nearest",
        )

        ax.scatter(*points .T, c="#334155"    ,             s=10 )
        ax.scatter(*centers.T, c=colors.colors, marker="*", s=230, edgecolors="black")

        ax.set_aspect  ("equal")
        ax.set_axis_off()

        strip.bar(
            range(len(covered)),
            1                  ,

            width=0.9,
            color=np.where(
                covered  ,
                "#168374",
                "#dce2ea",
            ),
        )

        strip.set_title   (
            f"S{i + 1} covers {covered.sum()} of {len(covered)} solutions",

            fontsize=10,
        )
        strip.set_axis_off()

    return fig


@app.cell(hide_code=True)
def _(references):
    mo.vstack([
        mo.md("""
        ## HOW MANY PARTITIONS DOES THE ELITE NEED?

        Each map shows one selected reference. Stars mark the five medians.
        Each strip follows the same cost order within an instance. Green marks
        covered solutions. Together the selected references cover every position.
        """),

        mo.hstack(
            [
                plot_case(*references[name])
                for name in ("rd100", "pr226")
            ],

            widths=[1, 2],
        ),
    ])


@app.cell
def _(tsplib):
    ts_paths = select_geometric_instances(tsplib, max_dimension=300)
    or_paths = select_instances          (root / "instances" / "or")
    return or_paths, ts_paths


@app.cell(hide_code=True)
def _():
    run_all = mo.ui.switch(value=True, label="Classify both libraries")

    mo.vstack([
        mo.md("""
        ## FULL CLASSIFICATION

        The TSPLIB set includes the local geometric instances with at most 300 nodes.
        It uses **p = 5** and reuses results for any of those instances already evaluated above.
        """),

        run_all,
    ])
    return (run_all,)


@app.function
def classification_table(library, rows):
    work     = sum(row["Class"] == "WORK" for row in rows)
    not_work = len(rows) - work

    return mo.vstack([
        mo.md(f"### {library}"                            ),
        mo.md(f"**{work} WORK** · **{not_work} NOT WORK**"),

        mo.ui.table(rows, selection=None, pagination=False),
    ])


@app.cell
def _(references, run_all, settings, ts_paths):
    mo.stop(not run_all.value)

    ts_rows = [
        (
            references[path.stem][0]
            if   path.stem in references
            else classify(path, **settings)[0]
        )
        for path in mo.status.progress_bar(ts_paths, title="TSPLIB")
    ]
    return (ts_rows,)


@app.cell(hide_code=True)
def _(ts_rows):
    classification_table("TSPLIB", ts_rows)


@app.cell
def _(or_paths, run_all, settings):
    mo.stop(not run_all.value)

    or_rows = [
        classify(path, **settings)[0]
        for path in mo.status.progress_bar(or_paths, title="OR-Library")
    ]
    return (or_rows,)


@app.cell(hide_code=True)
def _(or_rows):
    classification_table("OR-Library", or_rows)


if __name__ == "__main__":
    app.run()

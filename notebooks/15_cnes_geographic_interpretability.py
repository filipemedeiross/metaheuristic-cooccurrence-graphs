import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="CNES Geographic P-Median Interpretability",
    auto_download=["html"],
)

with app.setup:
    import sys

    from pathlib import Path

    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    from src.benchmark        import save_results
    from src.geographic_plots import CNES_PANELS, load_ibge_geography, plot_cnes_summary
    from src.cnes             import (
        assignment_rows   ,
        candidate_rows    ,
        municipality_names,
        read_instance     ,
        run_case          ,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # CNES GEOGRAPHIC p-MEDIAN INTERPRETABILITY
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Where do candidate stations recur in low-cost solutions for robotic telesurgery in Brazil? The 2026H1 instances record 1,734 oncological prostatectomies across 784 municipalities of residence. Restricted offers 299 eligible municipalities and Standard offers 670. Each run opens exactly $p$ stations from its candidate list, including eligible municipalities with observed surgical production. All stations are optional and uncapacitated. Assignments can cross state borders.

    For each origin $i$ with demand $w_i$, the cost of a station set $S$ uses the direct route distances in `DISTANCES_CANDIDATES`, giving $C(S)=\sum_i w_i \min_{j\in S} d_{ij}$. Dividing by total demand gives the mean distance per procedure. The straight lines on the maps connect municipal centroids.
    """)


@app.cell
def _():
    p_values   = (5, 10, 15)

    parameters = {
        "restarts" : 8  ,
        "max_iter" : 25 ,
        "factor"   : 1.0,

        "top_fraction" : 0.25,
        "cut_restarts" : 10  ,
        "cut_max_iter" : 1000,

        "seed" : 42,
    }
    return p_values, parameters


@app.cell
def _():
    _directory = root / "instances" / "cnes"

    if not (_directory / "states.geojson").is_file():
        raise FileNotFoundError("Download the inputs with python -m scripts.load_cnes.")

    instances = {
        scenario : read_instance(
            _directory / f"ccpmp_{scenario.lower()}_2026H1.txt"
        )
        for scenario in ("Restricted", "Standard")
    }

    names  = municipality_names(_directory)
    _codes = {
        code
        for data in instances.values()
        for code in data     .origins + data.candidates
    }

    centroids, state_rings = load_ibge_geography(_directory, _codes)
    return centroids, instances, names, state_rings


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## SEARCH AND ELITE MEMORY
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    K-medoids supplies the starts for tabu search. Restarts share one long-term memory within each run. We keep the cheapest $\lceil f\,|M|\rceil$ distinct solutions, where $f$ is the configured elite fraction. A graph edge counts how many retained solutions opened both municipalities. Every eligible municipality is a graph vertex. The seed controls Max-k-Cut. The native search randomizes its starts and tabu tenures, so rerunning it can change the structures.
    """)


@app.cell
def _(instances, p_values, parameters):
    _settings = [
        (scenario, p)
        for p        in p_values
        for scenario in instances
    ]

    cases     = [
        run_case(
                      scenario ,
            instances[scenario],
            p                  ,

            **parameters,
        )
        for scenario, p in mo.status.progress_bar(_settings, title="Solving municipal p-median instances")
    ]
    return (cases,)


@app.cell
def _(cases, names):
    summaries   = [case.summary                for case in cases]
    memberships = [candidate_rows(case, names) for case in cases]

    candidates  = [row for rows in memberships for row in rows]

    for _name, _rows in (
        ("summary"   , summaries ),
        ("candidates", candidates),
    ):
        save_results(_rows, root / "results" / f"cnes_{_name}.csv", float_precision=6)
    return candidates, memberships, summaries


@app.cell(hide_code=True)
def _(candidates, summaries):
    _columns = [
        "scenario"               ,
        "p"                      ,
        "origins"                ,
        "candidates"             ,
        "total_demand"           ,
        "total_cost_procedure_km",
        "weighted_mean_km"       ,
        "memory_size"            ,
        "elite_size"             ,
        "elite_cutoff"           ,
    ]

    mo.vstack([
        mo.md("## SOLUTIONS AND TRAVEL DISTANCES"),

        mo.ui.table(
            summaries,

            visible_columns=_columns,
            selection      =None    ,
            format_mapping ={
                "weighted_mean_km" : "{:.2f}",
            }
        ),

        mo.accordion({
            "Selected municipalities" : mo.ui.table(
                [
                    row
                    for row in candidates
                    if  row["selected"]
                ],

                selection      =None ,
                pagination     =False,
                visible_columns=[
                    "scenario"         ,
                    "p"                ,
                    "ibge"             ,
                    "municipality"     ,
                    "existing_provider",
                ],
            ),
        }),
    ])


@app.cell(hide_code=True)
def _(candidates, summaries):
    _tables = {}

    for _label, _prefixes in (
        ("Graph"           , ("cooccurrence_"             ,)),
        ("Maximum core"    , ("k_core_"                   ,)),
        ("Densest subgraph", ("densest_subgraph_"         ,)),
        ("Max-k-Cut"       , ("max_p_cut_"                ,)),
        ("Communities"     , ("nontrivial_", "communities_")),
    ):
        _metrics = [
            key
            for key in summaries[0]
            if  key.startswith(_prefixes) and key != "communities_count"
        ]

        _tables[_label] = mo.ui.table(
            summaries,

            selection      =None,
            visible_columns=[
                "scenario",
                "p"       ,

                *_metrics,
            ],
            format_mapping ={
                col : "{:.3f}"
                for col in _metrics
                if  isinstance(summaries[0][col], float)
            },
        )

    mo.vstack([
        mo.md(r"""
        ## STRUCTURE OF THE ELITE SOLUTIONS

        The **maximum core** contains all candidates at the highest unweighted core number.
        **Greedy peeling** seeks the subgraph with the largest internal edge weight per vertex.
        **Max-k-Cut** uses $k=p$ and maximizes the weight between groups. A high cut fraction
        means that frequently co-selected facilities tend to lie in different groups.
        **Greedy modularity** measures communities using co-occurrence weights. Only groups with
        at least two members receive community labels. Gray points on the cut map have no edges.
        """),

        mo.ui.tabs(_tables),

        mo.accordion(
            {
                "Membership by candidate municipality" : mo.ui.table(candidates, selection=None)
            }
        ),
    ])


@app.cell(hide_code=True)
def _(cases, centroids, memberships, names, state_rings):
    _directory = root / "docs"

    _directory.mkdir(exist_ok=True)

    geographic_maps = {}
    for _case, _rows in zip(cases, memberships, strict=True):
        _p = len(_case.best)

        _path    = _directory / f"cnes_{_case.scenario.lower()}_p{_p}.png"
        _exports = {
            None : _path,
        }

        if _p == 5:
            _folder = _directory / _path.stem

            _folder .mkdir (exist_ok=True)
            _exports.update(
                {
                    panel : _folder / f"{panel}.png"
                    for panel in CNES_PANELS
                }
            )

        for _panel, _output_path in _exports.items():
            _figure = plot_cnes_summary(
                _case      ,
                _rows      ,
                names      ,
                centroids  ,
                state_rings,

                panel=_panel,
            )

            _figure.savefig(_output_path, dpi=150, bbox_inches="tight")

        _label = f"{_case.scenario} · p = {_p}"

        geographic_maps.setdefault(_case.scenario, {})[f"p = {_p}"] = mo.image(
            _path,

            alt  =f"Ranked solutions and municipal graph memberships for {_label}",
            width="100%"                                                          ,
        )
    return (geographic_maps,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## GEOGRAPHIC INTERPRETATION
    """)


@app.cell(hide_code=True)
def _(geographic_maps):
    mo.vstack([
        mo.md("""### Restricted"""),

        mo.ui.tabs(geographic_maps["Restricted"]),
    ])


@app.cell(hide_code=True)
def _(geographic_maps):
    mo.vstack([
        mo.md("### Standard"),

        mo.ui.tabs(geographic_maps["Standard"])
    ])


if __name__ == "__main__":
    app.run()

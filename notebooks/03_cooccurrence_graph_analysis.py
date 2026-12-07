import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="medium",
    app_title="Co-occurrence Graph Analysis — Top 5%",
)


@app.cell
def _():
    import sys

    from pathlib import Path

    import numpy  as np
    import marimo as mo


    root = Path(__file__).resolve().parents[1]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


    import pymedian

    from src import partition, plots
    from src import cooccurrence as co

    return Path, co, mo, np, partition, plots, pymedian, root


@app.cell
def _():
    instance_name = "pmed11.txt"

    restarts = 8
    max_iter = 25
    factor   = 2.0

    top_fraction = 0.05
    cut_restarts = 30
    cut_max_iter = 2000

    seed = 42
    return (
        cut_max_iter,
        cut_restarts,
        factor,
        instance_name,
        max_iter,
        restarts,
        seed,
        top_fraction,
    )


@app.cell(hide_code=True)
def _(mo, top_fraction):
    mo.md(f"""
    # CO-OCCURRENCE GRAPH ANALYSIS — TOP {top_fraction:.0%} LTM
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Structural analysis of the best solutions stored in the long-term memory of the p-median solver. Solutions are ranked by cost and the first `ceil(memory size × fraction)` are retained, with a minimum of one. All facility indices below start at **0**; `*` marks the best solution.
    """)


@app.cell
def _(factor, instance_name, max_iter, pymedian, restarts, root):
    instances_dir = root / "instances" / "or"

    summary, details = pymedian.solve_pmedian(
        instances_dir / instance_name,

        restarts      =restarts,
        max_iter      =max_iter,
        factor        =factor  ,
        details_format="binary",
    )

    best_facilities = {
        facility - 1
        for facility in summary["tspmed_facilities"]
    }
    return best_facilities, details, summary


@app.cell
def _(co, details, top_fraction):
    elite     = co.select_elite_memory     (details["long_term_memory"], top_fraction)
    adjacency = co.cooccurrence_matrix     (elite.matrix)
    graph     = co.build_cooccurrence_graph(adjacency   )
    return adjacency, elite, graph


@app.cell
def _(Path, best_facilities, elite, mo, summary, top_fraction):
    mo.vstack(
        [
            mo.md(f"""
            ## SOLVER AND ELITE MEMORY

            **{Path(summary['instance']).stem}** · n = {summary['n']} · p = {summary['p']}

            Retained **{len(elite.costs)} / {summary['long_term_mem']} solutions**
            (top {top_fraction:.0%}); maximum retained cost: **{elite.cutoff:.1f}**.
            """),

            mo.ui.table(
                [
                    {
                        "solver"               : "K-Medoids",
                        "cost"                 : summary["kmedoids_cost"]                 ,
                        "facilities (0-based)" : sorted(f - 1 for f in summary["medoids"]),
                    },

                    {
                        "solver"               : "TSPMED",
                        "cost"                 : summary["tspmed_cost"] ,
                        "facilities (0-based)" : sorted(best_facilities),
                    },
                ],

                selection=None,
            ),
        ]
    )


@app.cell
def _(adjacency, graph, mo, plots, top_fraction):
    mo.vstack([
        mo.md(f"""
        ## FACILITY CO-OCCURRENCE NETWORK

        Each edge counts how many retained solutions select both facilities.
        The diagonal is zero. The graph includes all **{graph.number_of_nodes()}**
        facilities and **{graph.number_of_edges()}** edges, including isolated nodes.
        """),

        plots.heatmap(adjacency, f"Facility co-occurrence — Top {top_fraction:.0%} LTM"),
    ])


@app.cell
def _(best_facilities, co, graph, mo):
    communities = co.detect_communities(graph)

    mo.vstack([
        mo.md(f"""
        ## GREEDY MODULARITY COMMUNITIES

        Found **{len(communities)} communities**, including isolated facilities.
        Only groups with more than one node are shown. As in the source notebook,
        modularity uses the unweighted topology; mean co-occurrence uses edge weights.
        """),

        mo.ui.table(
            co.community_rows(graph, communities, best_facilities), selection=None
        ),
    ])


@app.cell
def _(adjacency, cut_max_iter, cut_restarts, partition, seed, summary):
    groups = summary["p"]

    labels, cut_weight, internal_weight = partition.max_p_cut_local_search(
        adjacency,
        groups   ,

        n_restarts=cut_restarts,
        max_iter  =cut_max_iter,
        seed      =seed        ,
    )
    return cut_weight, groups, internal_weight, labels


@app.cell
def _(
    adjacency,
    best_facilities,
    cut_weight,
    groups,
    internal_weight,
    labels,
    mo,
    partition,
):
    _total = cut_weight + internal_weight

    mo.vstack([
        mo.md(f"""
        ## ANTI-COMMUNITIES — MAX-p-CUT

        Partition into **{groups} groups**, maximizing co-occurrence weight between
        groups. Cut: **{cut_weight:.0f}** ({cut_weight / _total if _total else 0:.2%});
        internal weight: **{internal_weight:.0f}**.

        Groups may become empty during local search.

        Mean weight per internal pair:
        **{partition.internal_density(labels, adjacency):.4f}**;
        per external pair: **{partition.external_density(labels, adjacency):.4f}**.
        These weighted densities are counts per pair, not probabilities.
        """),

        mo.ui.table(partition.cluster_delta_stats(labels, adjacency, groups), selection=None),

        mo.ui.table(
            [
                {
                    "best facility" : f             ,
                    "cluster"       : int(labels[f]),
                }
                for f in sorted(best_facilities)
            ],

            selection=None,
        ),
    ])


@app.cell
def _(co, graph):
    metrics = co.facility_metrics(graph)
    return (metrics,)


@app.cell
def _(best_facilities, metrics, mo, np, plots):
    highest_core = int(metrics["k_core"].max())
    core_nodes   = set(
        np.flatnonzero(metrics["k_core"] == highest_core).tolist()
    )

    mo.vstack([
        mo.md(f"""
        ## K-CORE DECOMPOSITION

        Highest level: **{highest_core}**; facilities at that level:
        **{sorted(core_nodes)}**. Core levels use the unweighted graph.
        """),

        plots.core_plots(metrics["k_core"]),

        mo.ui.table(
            [
                {
                    "best facility" : f                        ,
                    "k_core"        : int(metrics["k_core"][f]),
                }
                for f in sorted(best_facilities)
            ],

            selection=None,
        ),
    ])
    return (core_nodes,)


@app.cell
def _(best_facilities, co, metrics, mo):
    mo.vstack([
        mo.md("""
        ## STRENGTH CENTRALITY

        Sum of incident co-occurrence weights; top 15 facilities.
        """),

        mo.ui.table(
            co.ranking_rows(
                metrics["strength"],
                best_facilities    ,
            ),

            selection=None,
            page_size=15  ,
        ),

        mo.md("""
        ## BETWEENNESS CENTRALITY

        Top 15 bridge facilities. Preserves the source notebook's convention:
        co-occurrence counts are used as shortest-path distances (`weight='weight'`).
        """),

        mo.ui.table(
            co.ranking_rows(
                metrics["betweenness"],
                best_facilities       ,
            ),

            selection=None,
            page_size=15  ,
        ),
    ])


@app.cell
def _(adjacency, best_facilities, co, elite, mo, np, plots):
    _threshold = max(1, int(np.ceil(len(elite.costs) / 5)))

    _cliques = co.find_cliques_greedy(adjacency, min_cooccurrence=_threshold)
    _rows    = co.clique_rows        (adjacency, elite.matrix, elite.costs, _cliques, best_facilities)

    _observed = [row for row in _rows if row["solutions"] > 0]

    _outputs = [
        mo.md(f"""
        ## GREEDY CLIQUE MINING

        Found **{len(_cliques)} cliques** (size ≥ 3), with pairwise co-occurrence
        ≥ **{_threshold}**. The first 10 are shown. Pairwise co-occurrence does not
        guarantee that the complete clique appears in a retained solution.
        """),

        mo.ui.table(_rows[:10], selection=None),
    ]

    if _observed:
        _best  = min  (_observed, key=lambda row: row["mean_cost"])
        _nodes = _best["facilities"]

        _outputs.append(
            plots.heatmap(
                adjacency[np.ix_(_nodes, _nodes)],

                "Clique with lowest mean solution cost",

                facilities     =_nodes         ,
                best_facilities=best_facilities,
            )
        )
    else:
        _outputs.append(mo.md("No clique occurs in full in the retained solutions."))

    mo.vstack(_outputs)


@app.cell
def _(adjacency, best_facilities, co, core_nodes, mo, np, plots):
    _dense, _density = co.densest_subgraph_greedy(adjacency, min_size=3)

    _nodes = sorted(_dense)

    _common = core_nodes & _dense
    _union  = core_nodes | _dense

    mo.vstack([
        mo.md(f"""
        ## GREEDY DENSEST SUBGRAPH

        Weighted peeling maximizes internal edge weight per node along its removal
        sequence. Selected facilities: **{_nodes}**; weight per node: **{_density:.4f}**.
        """),

        plots.heatmap(
            adjacency[np.ix_(_nodes, _nodes)],

            "Densest subgraph",

            facilities     =_nodes         ,
            best_facilities=best_facilities,
        ),

        mo.md(f"""
        ## STRUCTURAL OVERLAP

        Highest k-core and dense subgraph share **{len(_common)} facilities**:
        **{sorted(_common)}**. Jaccard similarity:
        **{len(_common) / len(_union) if _union else 0:.1%}**.

        Only in the highest k-core: **{sorted(core_nodes - _dense)}**.
        Only in the dense subgraph: **{sorted(_dense - core_nodes)}**.
        Best-solution facilities in the shared set:
        **{sorted(best_facilities & _common)}**.

        This overlap describes the current elite memory. The solver is stochastic,
        so costs, selected facilities and structural results may change between runs.
        """),
    ])


if __name__ == "__main__":
    app.run()

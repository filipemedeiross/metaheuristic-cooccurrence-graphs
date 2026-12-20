"""Compare candidate pools and assignments for a single TSPLIB removal"""

import numpy as np

from matplotlib.figure      import Figure
from matplotlib.patheffects import withStroke

from pymedian.encoding import to_one_based

from .plots              import draw_assignments
from .max_k_cut_variants import (
    BASELINE,
    ORIGINAL,

    Experiment   ,
    RemovalResult,
)


LABELS = {
    BASELINE : "All eligible facilities",
    ORIGINAL : "Original Max-k-Cut"     ,

    "max_k_cut_mst_trajectory"         : "MST trajectory"          ,
    "max_k_cut_pairwise_trajectory"    : "Pairwise trajectory"     ,
    "max_k_cut_mst_range_guard"        : "MST · Range guard"       ,
    "max_k_cut_pairwise_range_guard"   : "Pairwise · Range guard"  ,
    "max_k_cut_mst_voronoi_guard"      : "MST · Voronoi guard"     ,
    "max_k_cut_pairwise_voronoi_guard" : "Pairwise · Voronoi guard",

    "random_original_pool_size"  : "Random control" ,
    "nearest_original_pool_size" : "Nearest control",
}


def removal_rows(results: dict[str, RemovalResult], position: int) -> list[dict]:
    """Use the same one-based TSPLIB node IDs in the table and maps"""

    return [
        {
            "Variant" : LABELS[name],

            "Pool size"  : len(result.pool),
            "Candidates" :    (
                "All non-reference nodes"
                if   name == BASELINE
                else ", ".join(map(str, to_one_based(result.pool))) or "Empty pool"
            ),

            "Replacement"     : result.solution[position] + 1 if result.solution else None,
            "Open facilities" : to_one_based(sorted(             result.solution        )),
            "Cost"            :                                  result.cost              ,
        }
        for name, result in results.items()
    ]


def _annotate(axis, coordinates, facilities):
    for node in facilities:
        axis.annotate(
            str(node + 1),
            coordinates[node],

            zorder    =5              ,
            fontsize  =8              ,
            xytext    =(5, 4)         ,
            color     ="#17212f"    ,
            textcoords="offset points",

            path_effects=[withStroke(linewidth=2, foreground="white")],
        )


def _draw_solution(axis, case, solution, line_limit):
    draw_assignments(
        axis            ,
        case.coordinates,
        case.distances  ,
        solution        ,

        line_limit=line_limit,
    )

    _annotate(axis, case.coordinates, solution)


def plot_reference(case: Experiment, position: int, line_limit: int | None = None) -> Figure:
    figure = Figure(figsize=(8, 5), layout="constrained")

    axis = figure.subplots()

    axis.set         (
        title =f"{case.name} · Reference cost {case.reference_cost:,}",
        aspect="equal"                                                ,
    )
    axis.set_axis_off()

    _draw_solution(
        axis,
        case,
        case.reference,
        line_limit    ,
    )

    axis.scatter(
        *case.coordinates[case.reference[position]],

        s         =225,
        zorder    =4  ,
        linewidths=1.5,
        facecolors="none"     ,
        edgecolors="#d73027",
    )

    return figure


def _draw_pool(axis, case, position, result):
    points = case  .coordinates
    fixed  = case  .reference[:position            ] + case.reference[position + 1:]
    chosen = result.solution [position:position + 1]

    axis.scatter(
        *points.T,

        s         =10,
        c         ="#cbd5e1",
        edgecolors="none"     ,
    )

    for nodes, label, marker, color, size in (
        (result.pool               , "Candidate"         , "o", "#2684b5", 30 if len(result.pool) <= 40 else 14),
        (fixed                     , "Fixed facility"    , "*", "#17212f", 120),
        ([case.reference[position]], "Removed facility"  , "X", "#d73027", 95 ),
        (chosen                    , "Chosen replacement", "D", "#158552", 60 ),
    ):
        axis.scatter(
            *points[list(nodes)].T,

            c     =color ,
            s     =size  ,
            label =label ,
            marker=marker,

            edgecolors="white",
            linewidths=0.5    ,
        )

    _annotate(axis, points, fixed + chosen)


def plot_variants(
    case    : Experiment,
    position: int       ,
    results : dict[str, RemovalResult],

    *,

    pools     : bool        = False,
    line_limit: int  | None = None ,
) -> Figure:
    """Draw the same scenario in each panel, including variants with no candidates"""

    width, height = np.ptp(case.coordinates, axis=0)

    ratio   = np.clip(
        height / width
        if   width
        else 1,

        0.45,
        1.3 ,
    )

    columns = 5
    rows    = (len(results) + columns - 1) // columns

    figure = Figure(figsize=(15, rows * (3 * ratio + 0.7) + 0.6), layout="constrained")

    axes = figure.subplots(
        rows   ,
        columns,

        sharex =True ,
        sharey =True ,
        squeeze=False,
    ).ravel()

    removed = case.reference[position] + 1

    title = "Candidate pools" if pools else "Reoptimized solutions"

    figure.suptitle(f"{case.name} · {title} after removing facility {removed}")

    for axis, (name, result) in zip(axes, results.items()):
        axis.set_aspect  ("equal")
        axis.set_axis_off()

        if pools:
            _draw_pool(axis, case, position, result)

            detail = f"Pool size {len(result.pool)}"
        elif result.solution:
            _draw_solution(axis, case, result.solution, line_limit)

            detail = f"Cost {result.cost:,}"
        else:
            detail = "Empty pool"

            axis.text(
                0.5,
                0.5,

                "No feasible replacement",

                ha       ="center",
                va       ="center",
                color    ="#64748b"   ,
                transform=axis.transAxes,
            )

        axis.set_title(f"{LABELS[name]}\n{detail}", fontsize=10)

    for axis in axes[len(results):]:
        axis.set_axis_off()

    if pools:
        handles, labels = axes[0].get_legend_handles_labels()

        figure.legend(
            handles,
            labels ,

            ncols  =4    ,
            frameon=False,
            loc    ="outside lower center",
        )

    return figure

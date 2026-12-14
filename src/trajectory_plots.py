"""Geometric and cost comparisons for swap-trajectory experiments"""

import numpy    as np
import networkx as nx

from math                   import ceil
from matplotlib.figure      import Figure
from collections.abc        import Sequence
from matplotlib             import colormaps
from matplotlib.collections import LineCollection

from .plots             import heatmap
from .swap_trajectories import Solution
from .cooccurrence      import build_cooccurrence_graph
from .trajectory        import MemoryStructure, TrajectoryAnalysis


ORIGINAL_COLOR   = "#2563a7"
TRAJECTORY_COLOR = "#d36324"
INACTIVE_COLOR   = "#cbd5e1"


def _palette(count: int) -> np.ndarray:
    return colormaps["tab10" if count <= 10 else "tab20"].resampled(max(1, count))(
        np.arange(count)
    )


def _draw_solution(axis, analysis: TrajectoryAnalysis, solution: Solution, title: str) -> None:
    coordinates = analysis.coordinates
    nearest     = analysis.distances[:, solution].argmin(axis=1)

    colors = _palette(len(solution))[nearest]

    assigned = np.asarray(solution)[nearest]
    segments = np.stack  ((coordinates, coordinates[assigned]), axis=1)

    axis.add_collection(
        LineCollection(segments, colors=colors, linewidths=0.6, alpha=0.55)
    )

    axis.scatter(*coordinates                .T, c=colors     , s=13, edgecolors="none"   )
    axis.scatter(*coordinates[list(solution)].T, c="#17212f", s=85, marker="*", zorder=3)

    axis.set         (title=title, aspect="equal")
    axis.set_axis_off()


def _group_colors(memory: MemoryStructure) -> dict:
    best_groups = [
        memory.labels[node]
        for node in memory.best
        if  memory.labels[node] >= 0
    ]

    ordered = dict.fromkeys(
        best_groups + sorted(set(memory.labels) - {-1})
    )

    return dict(zip(ordered, _palette(len(ordered))))


def _draw_cut(axis, coordinates: np.ndarray, memory: MemoryStructure, title: str) -> None:
    palette = _group_colors(memory)

    colors = [
        palette.get(group, INACTIVE_COLOR)
        for group in memory.labels
    ]

    best = list(memory.best)

    axis.scatter(*coordinates.T, c=colors, s=18, edgecolors="none")
    axis.scatter(
        *coordinates[best].T,

        c=[colors[node] for node in best],

        s         =70 ,
        zorder    =3  ,
        marker    ="^",
        linewidths=0.8,
        edgecolors="#17212f",
    )

    axis.set         (title=title, aspect="equal")
    axis.set_axis_off()


def plot_partition_comparison(analysis: TrajectoryAnalysis) -> Figure:
    figure = Figure(figsize=(13.5, 4.2), layout="constrained")

    best, original, completed = figure.subplots(1, 3)

    _draw_solution(best     , analysis            , analysis.original.best, "Best original solution")
    _draw_cut     (original , analysis.coordinates, analysis.original     , "Max-p-Cut · Original"  )
    _draw_cut     (completed, analysis.coordinates, analysis.completed    , "Max-p-Cut · Completed" )

    return figure


def plot_fixed_solutions(analysis: TrajectoryAnalysis) -> Figure:
    figure = Figure(figsize=(8.5, 6.5), layout="constrained")

    axes = figure.subplots(2, 2).ravel()

    for index, (axis, solution) in enumerate(zip(axes, analysis.completion.solutions[:3])):
        _draw_solution(axis, analysis, solution, f"S{index + 1} · Cost {analysis.costs[index]:,}")

    _draw_cut(axes[-1], analysis.coordinates, analysis.original, "Max-p-Cut · Original")

    return figure


def _draw_facility_graph(axis, graph, positions, memory: MemoryStructure, title: str) -> None:
    colors = _group_colors(memory)

    nx.draw_networkx_edges(
        graph    ,
        positions,

        ax        =axis,
        alpha     =0.65,
        edge_color="#64748b",

        width=[
            0.8 + data["weight"]
            for _, _, data in graph.edges(data=True)
        ],
    )
    nx.draw_networkx_nodes(
        graph    ,
        positions,

        ax        =axis   ,
        node_size =440    ,
        edgecolors="white",

        node_color=[
            colors.get(
                memory.labels[node],
                INACTIVE_COLOR     ,
            )
            for node in graph
        ],
    )
    nx.draw_networkx_labels(
        graph    ,
        positions,

        ax       =axis,
        font_size=9   ,

        labels={node : str(node + 1) for node in graph},
    )

    axis.set         (title=title, aspect="equal")
    axis.set_axis_off()


def plot_facility_graph(analysis: TrajectoryAnalysis) -> Figure:
    memory = analysis.original

    graph = (
        build_cooccurrence_graph(memory.adjacency   ).
        subgraph                (memory.active_nodes)
    )

    figure = Figure(figsize=(7, 5.5), layout="constrained")

    _draw_facility_graph(
        figure.subplots(), graph, analysis.coordinates, memory, "Original facility co-occurrence"
    )

    return figure


def plot_induced_comparison(analysis: TrajectoryAnalysis, facilities: Solution) -> Figure:
    """Reuse the original component layout and weight scale across both memories"""

    index = np.ix_(facilities, facilities)

    original = (
        build_cooccurrence_graph(analysis  .original.adjacency).
        subgraph                (facilities)
    )

    components = sorted(
        nx.connected_components(original), key=lambda nodes: (-len(nodes), min(nodes))
    )

    positions = {}
    for column, component in enumerate(components):
        nodes  = sorted  (component)
        points = analysis.coordinates[nodes]

        scale    = np.ptp(points, axis=0).max() or 1
        centered = (points - points.mean(axis=0)) / scale + (1.6 * column, 0)

        positions.update(zip(nodes, centered))

    figure = Figure(figsize=(10, 8.8), layout="constrained")

    graphs, matrices = figure.subplots(2, 2, height_ratios=(3, 4))

    vmax = analysis.completed.adjacency[index].max()
    for graph_axis, matrix_axis, memory, name in zip(
        graphs  ,
        matrices,

        (analysis.original, analysis.completed),
        ("Original"       , "Completed"       ),
    ):
        graph = (
            build_cooccurrence_graph(memory.adjacency).
            subgraph                (facilities      )
        )

        count = nx.number_connected_components(graph)

        _draw_facility_graph(
            graph_axis, graph, positions, memory, f"{name} · Components {count}"
        )

        graph_axis.set_aspect    ("auto")
        graph_axis.set_box_aspect(0.65  )

        heatmap(
            memory.adjacency[index],
            name                   ,

            facilities=[node + 1 for node in facilities],

            ax  =matrix_axis,
            vmax=vmax       ,
        )

    return figure


def plot_swap_graph(analysis: TrajectoryAnalysis, seed: int = 42) -> Figure:
    completion = analysis  .completion
    graph      = completion.completed_graph

    figure = Figure(figsize=(8, 3.6), layout="constrained")

    axis = figure.subplots()

    positions = nx.spring_layout(graph, seed=seed)

    nx.draw_networkx_edges(
        graph    ,
        positions,

        ax        =axis,
        width     =1.5 ,
        edge_color="#64748b",
    )

    for nodes, color, name in (
        (range(completion.original_count            ), ORIGINAL_COLOR  , "Original"  ),
        (range(completion.original_count, len(graph)), TRAJECTORY_COLOR, "Trajectory"),
    ):
        if nodes:
            nx.draw_networkx_nodes(
                graph    ,
                positions,

                nodelist  =list(nodes),
                ax        =axis   ,
                node_color=color  ,
                node_size =620    ,
                edgecolors="white",
                label     =name   ,
            )

    nx.draw_networkx_labels(
        graph    ,
        positions,

        labels={node: f"S{node + 1}" for node in graph},

        ax         =axis   ,
        font_color ="white",
        font_weight="bold" ,
    )

    axis.legend      (loc  ="best"                         )
    axis.set         (title="Completed solution swap graph")
    axis.set_axis_off()

    return figure


def plot_costs(analyses: Sequence[TrajectoryAnalysis], *, normalized: bool = False) -> Figure:
    """Show paired cost distributions, optionally relative to each instance minimum"""

    figure = Figure(figsize=(8, 3.6), layout="constrained")

    axis = figure.subplots()

    positions = np.arange(len(analyses))

    for offset, color, label in (
        (-0.17, ORIGINAL_COLOR  , "Original" ),
        ( 0.17, TRAJECTORY_COLOR, "Completed"),
    ):
        values = []

        for analysis in analyses:
            costs = analysis.original_costs if offset < 0 else analysis.costs

            if normalized:
                best  = analysis.costs.min()
                costs = (costs / best - 1) * 100 if best else np.where(costs == 0, 0, np.nan)

            values.append(costs)

        axis.boxplot(
            values,

            positions   =positions + offset,
            widths      =0.28 ,
            manage_ticks=False,
            patch_artist=True ,
            label       =label,

            boxprops   ={"facecolor" : color, "alpha": 0.7},
            medianprops={"color"     : "#17212f"},
        )

    axis.legend()

    axis.set_xticks(positions, [analysis.name for analysis in analyses])
    axis.set_ylabel("Gap from best cost (%)" if normalized else "Cost" )

    axis.grid(axis="y", alpha=0.25)

    return figure


def plot_completed_solutions(analysis: TrajectoryAnalysis) -> Figure:
    """Display assignments for every solution, identifying trajectory additions"""

    solutions = analysis.completion.solutions
    columns   = 4
    rows      = ceil(len(solutions) / columns)

    figure = Figure(figsize=(11, 2.25 * rows), layout="constrained")

    axes = figure.subplots(rows, columns, squeeze=False).ravel()

    for index, (axis, solution) in enumerate(zip(axes, solutions)):
        added  = index >= analysis.completion.original_count
        origin = "Trajectory" if added else "Original"

        _draw_solution(axis, analysis, solution, f"S{index + 1} · {analysis.costs[index]:,} · {origin}")

        axis.title.set(color=TRAJECTORY_COLOR if added else ORIGINAL_COLOR, fontsize=9)

    for axis in axes[len(solutions):]:
        axis.set_axis_off()

    return figure

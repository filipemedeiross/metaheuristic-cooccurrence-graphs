"""Matplotlib figures shared by the co-occurrence analysis notebooks"""

from collections.abc import Iterable, Sequence

import numpy             as np
import matplotlib.pyplot as plt

from matplotlib.axes        import Axes
from matplotlib.figure      import Figure
from numpy.typing           import ArrayLike
from matplotlib             import colormaps
from matplotlib.patheffects import withStroke
from matplotlib.collections import LineCollection


def facility_palette(count: int) -> np.ndarray:
    return colormaps[
        "tab10"
        if   count <= 10
        else "tab20"
    ].resampled(max(1, count))(
        np.arange(count)
    )


def draw_assignments(
    axis       : Axes      ,
    coordinates: np.ndarray,
    distances  : np.ndarray,
    solution   : Sequence[int],

    *,

    facility_coordinates: np.ndarray | None = None,
    line_limit          : int        | None = None,
    palette             : np.ndarray | None = None,
) -> None:
    """Color nodes by nearest open facility, keeping colors in solution order"""

    if facility_coordinates is None:
        facility_coordinates = coordinates

    nearest = distances[:, solution].argmin(axis=1)

    if palette is None:
        palette = facility_palette(len(solution))

    colors   =            palette  [nearest]
    assigned = np.asarray(solution)[nearest]

    nodes = np.arange(len(coordinates))
    if line_limit is not None and line_limit < len(nodes):
        nodes = np.random.default_rng(42).choice(nodes, size=line_limit, replace=False)

    segments = np.stack(
        (
            coordinates         [         nodes ],
            facility_coordinates[assigned[nodes]],
        ),

        axis=1,
    )

    axis.add_collection(
        LineCollection(
            segments,

            alpha     =0.55,
            linewidths=0.6 ,
            colors    =colors[nodes],
        )
    )

    axis.scatter(*coordinates                         .T, c=colors   , s=13, edgecolors="none"   )
    axis.scatter(*facility_coordinates[list(solution)].T, c="#17212f", s=85, marker="*", zorder=3)


def annotate_facilities(
    axis       : Axes,
    coordinates: np.ndarray   ,
    facilities : Sequence[int],
) -> None:
    """Label selected facilities with their one-based IDs"""

    for node in facilities:
        axis.annotate(
            str(node + 1)    ,
            coordinates[node],

            zorder      =5              ,
            fontsize    =8              ,
            xytext      =(5, 4)         ,
            color       ="#17212f"    ,
            textcoords  ="offset points",
            path_effects=[withStroke(linewidth=2, foreground="white")],
        )


def heatmap(
    matrix : ArrayLike,
    title  : str      ,

    facilities      : Sequence[int] | None = None,
    best_facilities : Iterable[int]        = ()  ,

    *,

    ax  : Axes  | None = None,
    vmax: float | None = None,
) -> Figure:
    """Plot co-occurrence counts, marking best-solution facilities with ``*``"""

    values = np.asarray(matrix)

    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square and two-dimensional.")

    size    = len  (values)
    indices = range(size  ) if facilities is None else facilities

    if ax is None:
        figure, axis = plt.subplots (figsize=(8, 6), layout="constrained")
    else:
        figure, axis = ax.get_figure(), ax

    axis.set_title(title)

    if not size:
        axis.text(
            0.5,
            0.5,

            "No facilities to display",

            ha="center",
            va="center",
        )

        axis.set_axis_off()

        return figure

    image = axis.imshow(
        values,

        cmap         ="YlOrRd" ,
        interpolation="nearest",
        vmax         =vmax     ,
    )

    figure.colorbar(image, ax=axis, label="Co-occurrence count")

    ticks = np.linspace(0, size - 1, min(size, 15), dtype=int)
    best  = set        (best_facilities)

    tick_labels = [
        f"{indices[i]}{'*' if indices[i] in best else ''}"
        for i in ticks
    ]

    axis.set_xticks(ticks, tick_labels, rotation=90 if size > 15 else 0)
    axis.set_yticks(ticks, tick_labels)

    axis.set_xlabel("Facility index" + (" (* = best solution)" if best else ""))
    axis.set_ylabel("Facility index")

    return figure


def core_plots(core_values: ArrayLike) -> Figure:
    """Show facility k-core levels (k >= 2) and their full distribution"""

    values = np.asarray(core_values)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")

    scatter_axis, count_axis = axes

    selected = np.flatnonzero(values >= 2)
    if selected.size:
        scatter = scatter_axis.scatter(
            selected        ,
            values[selected],

            c    =values[selected],
            cmap ="viridis"       ,
            alpha=0.7             ,
        )

        figure.colorbar(
            scatter,

            ax   =scatter_axis  ,
            label="k-core level",
        )
    else:
        scatter_axis.text(
            0.5,
            0.5,

            "No facilities with k-core >= 2",

            ha       ="center",
            va       ="center",
            transform=scatter_axis.transAxes,
        )

    scatter_axis.set (
        title ="Facility k-Core Decomposition",
        xlabel="Facility index",
        ylabel="k-core level"  ,
    )

    scatter_axis.grid(alpha=0.3)

    levels, counts = np.unique(values, return_counts=True)

    count_axis.bar       (levels, counts)
    count_axis.set_xticks(levels)

    count_axis.set(
        title ="Facilities by k-Core Level",
        xlabel="k-core level"              ,
        ylabel="Number of facilities"      ,
    )

    count_axis.grid(axis="y", alpha=0.3)

    return figure

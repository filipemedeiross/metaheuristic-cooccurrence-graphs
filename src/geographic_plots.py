"""Geographic views of p-median solutions and their elite co-occurrence graphs"""

import json

from pathlib   import Path
from textwrap  import fill
from math      import floor
from functools import cache
from colorsys  import hsv_to_rgb

import numpy    as np
import networkx as nx

from matplotlib.figure      import Figure
from matplotlib.lines       import Line2D
from matplotlib             import colormaps
from matplotlib.ticker      import MaxNLocator
from matplotlib.collections import PolyCollection
from matplotlib.colors      import BoundaryNorm  , ListedColormap

from .max_k_cut_variants import Experiment
from .partition          import active_max_p_cut
from .plots              import annotate_facilities     , draw_assignments   , facility_palette
from .cooccurrence       import build_cooccurrence_graph, cooccurrence_matrix, densest_subgraph_greedy


@cache
def _country_rings() -> list[np.ndarray]:
    path = Path(__file__).resolve().parents[1] / "data" / "natural_earth_110m_countries.geojson"

    countries = json.loads(
        path.read_text(encoding="utf-8")
    )["features"]

    return [
        np.asarray(ring)
        for country in countries
        for polygon in country["geometry"]["coordinates"]
        for ring    in polygon
    ]


def _map_coordinates(lonlat: np.ndarray) -> np.ndarray:
    """Keep the study area continuous by placing the seam in its largest longitude gap"""

    points    = lonlat.copy()
    longitude = np    .sort(points[:, 0])

    gaps = np.diff(
        longitude,

        append=longitude[0] + 360,
    )
    west = longitude[(gaps.argmax() + 1) % len(longitude)]

    points[points[:, 0] < west, 0] += 360

    return points


def _draw_basemap(axes, points: np.ndarray) -> None:
    padding = np.maximum(np.ptp(points, axis=0) * 0.08, 0.5)

    west, south = points.min(axis=0) - padding
    east, north = points.max(axis=0) + padding

    worlds = range(
        floor((west + 180) / 360)    ,
        floor((east + 180) / 360) + 1,
    )

    rings = [
        ring + (360 * world, 0)
        for world in worlds
        for ring  in _country_rings()
    ]

    aspect = 1 / np.cos(np.deg2rad((north + south) / 2))

    for axis in axes:
        axis.set(
            xlim=(west , east ),
            ylim=(south, north),

            aspect   =aspect     ,
            facecolor="#e6f0f4",
        )

        axis.add_collection(
            PolyCollection(
                rings,

                facecolors="#faf8f0",
                edgecolors="#a9aca5",

                linewidths=0.45,
                zorder    =0   ,
            ),

            autolim=False,
        )

        axis.xaxis.set_major_locator  (MaxNLocator(5))
        axis.xaxis.set_major_formatter(lambda x, _: f"{(x + 180) % 360 - 180:g}°")
        axis.yaxis.set_major_formatter("{x:g}°"      )

        axis.tick_params(labelsize=8)


def plot_geographic_summary(case: Experiment) -> Figure:
    """Draw all four panels for a GEO case with a shared geographic extent"""

    if case.coordinates is None:
        raise ValueError("Geographic maps require longitude and latitude for every node.")

    points = _map_coordinates(case.coordinates)
    best   = list            (case.reference  )

    p = len(best)

    adjacency         = cooccurrence_matrix    (case.elite)
    labels, cut_share = active_max_p_cut       (adjacency, p                 )
    dense, density    = densest_subgraph_greedy(adjacency, min_size=max(3, p))

    cores  = nx.core_number(
        build_cooccurrence_graph(adjacency)
    )
    levels = [
        cores[node]
        for node in range(len(points))
    ]

    figure = Figure(figsize=(12, 8), layout="compressed")

    axes = figure.subplots(
        2,
        2,

        sharex=True,
        sharey=True,
    ).ravel()

    solution, cut, subgraph, core = axes

    _draw_basemap(axes, points)

    palette = facility_palette(max(10, p))[:p]

    draw_assignments   (solution, points, case.distances, best, palette=palette)
    annotate_facilities(solution, points,                 best)

    solution.set_title(f"Best tabu search solution · cost {case.reference_cost:,}")

    active = labels >= 0
    for axis in (cut, subgraph):
        axis.scatter(*points.T, s=13, color="#90999f", edgecolors="none")

    groups      = np.arange(1, p + 1)
    color_index = np.full  (p,    -1)

    for index, group in enumerate(labels[best]):
        if group >= 0 and color_index[group] == -1:
            color_index[group] = index

    color_index[color_index == -1] = np.setdiff1d(np.arange(p), color_index)

    colors = ListedColormap(palette[color_index])

    group_map = cut.scatter(
        *points[active].T,

        c         =labels[active] + 1,
        s         =25    ,
        cmap      =colors,
        edgecolors="none",
        norm      =BoundaryNorm(np.arange(p + 1) + 0.5, p),
    )

    figure.colorbar(
        group_map,

        ax    =cut    ,
        ticks =groups ,
        label ="Group",
        shrink=0.75   ,
    )

    cut.set_title(f"Max-k-Cut · cut share {cut_share:.1%}")

    subgraph.scatter(
        *points[sorted(dense)].T,

        s         =32,
        color     ="#c65219",
        edgecolors="none"     ,
    )

    subgraph.set_title(
        f"Densest subgraph · {len(dense)} nodes · density {density:.2f}"
    )

    core_map = core.scatter(
        *points.T,

        c         =levels   ,
        s         =22       ,
        vmin      =0        ,
        edgecolors="none"   ,
        cmap      ="viridis",
    )

    figure.colorbar(
        core_map,

        ax    =core,
        shrink=0.75,
        label ="Core number"                     ,
        ticks =MaxNLocator(integer=True, nbins=6),
    )

    core.set_title(f"Core number · maximum {max(levels)}")

    for axis in (cut, subgraph, core):
        axis.scatter(
            *points[best].T,

            s         =80    ,
            zorder    =4     ,
            facecolors="none",
            edgecolors="#17212f",
        )

    figure.suptitle (f"{case.name} · {len(points)} locations · elite size {len(case.elite.matrix)}")
    figure.supxlabel("Stars and rings mark open facilities. Orange marks the dense subgraph."      , fontsize=9)

    return figure


def load_ibge_geography(
    directory: Path    ,
    codes    : set[str],
) -> tuple[dict, list[np.ndarray]]:
    """Project official SIRGAS 2000 meshes before computing municipal centroids"""

    from pyproj import Transformer

    from shapely.geometry import shape
    from shapely.ops      import transform
    from shapely          import get_parts, make_valid

    project = Transformer.from_crs(
        4674,
        5880,

        always_xy=True,
    ).transform

    def geometries(filename, wanted=None):
        features = json.loads(
            (
                directory / filename
            ).read_text(encoding="utf-8-sig")
        )["features"]

        for feature in features:
            code = str(feature["properties"]["codarea"])

            if wanted is None or code in wanted:
                geometry = shape(feature["geometry"])

                if not geometry.is_valid:
                    geometry = make_valid(geometry)

                yield code, transform(project, geometry)

    centroids = {
        code : polygon.centroid.coords[0]
        for code, polygon in geometries("municipalities.geojson", codes)
    }

    if missing := codes - centroids.keys():
        raise ValueError(f"Missing municipal centroids for IBGE codes {sorted(missing)}")

    states = dict(geometries("states.geojson"))

    if len(states) != 27:
        raise ValueError(f"Expected 27 federative units, found {len(states)}")

    rings = [
        np.asarray(polygon.exterior.coords)
        for geometry in states.values(        )
        for polygon  in get_parts    (geometry)
        if  polygon.geom_type == "Polygon"
    ]

    return centroids, rings


def _group_palette(count: int) -> np.ndarray:
    """Keep neutral gray exclusively for candidates outside the colored groups"""

    colors = np.asarray    (colormaps["tab20"].colors  )
    colors = np.concatenate((colors[::2], colors[1::2]))

    colors = colors[np.ptp(colors, axis=1) > 0.12]
    if count <= len(colors):
        return colors[:count]

    return np.array(
        [
            hsv_to_rgb((i * 0.618034) % 1, 0.74, 0.78)
            for i in range(count)
        ]
    )


CNES_PANELS = {
    "best_solutions"   : "Best solutions"           ,
    "k_cores"          : "Highest distinct k-cores" ,
    "densest_subgraph" : "Densest subgraph"         ,
    "max_k_cut"        : "Max-k-Cut"                ,
    "communities"      : "Non-singleton communities",
}


def plot_cnes_summary(case, rows, names, centroids, rings, *, panel: str | None = None) -> Figure:
    """Draw the CNES overview or one of its five panels as a standalone figure"""

    data = case.instance

    points  = np.array([centroids[code] for code in data.candidates])
    origins = np.array([centroids[code] for code in data.origins   ])

    places = [
        names[code]
        for code in data.candidates
    ]
    best   = case.best

    figure = Figure(figsize=(16, 6))

    neutral  = "#a4adb2"
    retained = "#007078"
    added    = "#c65318"

    def basemap(spec, title, *, structural=True):
        axis = figure.add_subplot(spec)

        axis.add_collection(
            PolyCollection(
                rings,

                facecolors="#faf8f0",
                edgecolors="#abb2b5",

                linewidths=0.5,
                zorder    =0  ,
            )
        )

        axis.autoscale_view()
        axis.set_aspect    ("equal")
        axis.set_axis_off  ()

        axis.set_title(title, fontsize=12, fontweight="bold")

        if structural:
            axis.scatter(*points      .T, s=10, color     =neutral, edgecolors="none"  )
            axis.scatter(*points[best].T, s=69, facecolors="none" , edgecolors="#17212f", linewidths=1.0, zorder=5)

        return axis

    def highlight(axis, members, color):
        axis.scatter(*points[sorted(members)].T, s=26, color=color, edgecolors="none", zorder=3)

    def member_names(nodes, width):
        labels = [
            ("★\u00a0" if i in best else "") + places[i].replace(" (", "\u00a0(")
            for i in sorted(nodes, key=places.__getitem__)
        ]

        return fill(
            ", ".join(labels),

            width           =width,
            break_long_words=False,
            break_on_hyphens=False,
        )

    def map_row(slot, titles, captions, *, solution_colors=None):
        count = len(titles)

        map_height  =        min(3.15, 15 / count)
        text_height = 0.23 * max(text.count("\n") + 1 for text in captions)

        grid = slot.subgridspec(2, count, height_ratios=[map_height, text_height], hspace=0.05)

        axes = []
        for i, (title, caption) in enumerate(zip(titles, captions, strict=True)):
            axes.append(
                basemap(
                    grid[0, i],
                    title     ,

                    structural=solution_colors is None,
                )
            )

            key = figure.add_subplot(grid[1, i])

            key.set_axis_off()

            if solution_colors is None:
                key.text(
                    0.5    ,
                    1      ,
                    caption,

                    ha       ="center"     ,
                    va       ="top"        ,
                    fontsize =10           ,
                    transform=key.transAxes,
                )
            else:
                handles = [
                    Line2D(
                        [],
                        [],

                        marker    ="o"   ,
                        markersize=5     ,
                        color     =c     ,
                        linestyle ="none",
                    )
                    for c in solution_colors[i]
                ]

                key.legend(
                    handles             ,
                    caption.splitlines(),

                    loc          ="upper center",
                    frameon      =False         ,
                    fontsize     =9.5,
                    borderaxespad=0  ,
                    labelspacing =0.2,
                    handlelength =0.7,
                )

        return axes, map_height + text_height + 0.3

    def draw_solutions(slot):
        solutions = case.top_solutions

        sites = sorted(
            {
                i
                for _, selected in solutions
                for i           in selected
            }
        )

        site_colors = dict(
            zip(
                                   sites  ,
                _group_palette(len(sites)),

                strict=True,
            )
        )

        palettes = [
            np.array(
                [
                    site_colors[i]
                    for i in selected
                ]
            )
            for _, selected in solutions
        ]

        solution_axes, height = map_row(
            slot,

            [
                f"Solution {rank}\n{cost:,} procedure-km"
                for rank, (cost, _) in enumerate(solutions, 1)
            ],

            [
                "\n".join(
                    places[i]
                    for i in selected
                )
                for _, selected in solutions
            ],

            solution_colors=palettes,
        )

        for axis, (_, selected), palette in zip(solution_axes, solutions, palettes, strict=True):
            draw_assignments(
                axis          ,
                origins       ,
                data.distances,
                selected      ,

                facility_coordinates=points ,
                palette             =palette,
            )

        return height

    def draw_cores(slot):
        levels     = np.array ([row["core_number"] for row in rows])
        thresholds = np.unique(levels)[::-1][:3]

        cores = [
            set(np.flatnonzero(levels >= k))
            for k in thresholds
        ]

        additions = [
            core - previous
            for core, previous in zip(cores, [set(), *cores[:-1]], strict=True)
        ]

        core_axes, height = map_row(
            slot,

            [
                f"{k}-core · {len(core)} municipalities"
                for k, core in zip(thresholds, cores)
            ],

            [
                ("Maximum core\n" if i == 0 else "Added at this level\n") + member_names(nodes, 57)
                for i, nodes in enumerate(additions)
            ],
        )

        for i, (axis, core, new) in enumerate(zip(core_axes, cores, additions, strict=True)):
            highlight(axis, core, retained)

            if i:
                highlight(axis, new, added)

        return height

    def draw_dense(slot):
        dense = case.structure.dense
        text  = member_names(  dense, 45)

        axes, height = map_row(
            slot,

            [f"Densest subgraph · {len(dense)} municipalities"],
            [text                                             ],
        )

        highlight(axes[0], dense, added)

        return height

    def draw_cut(slot):
        groups = [
            {
                i
                for i, row in enumerate(rows)
                if  row["cut_group"] == g
            }
            for g in range(1, len(best) + 1)
        ]

        group_text = [
            member_names(group, 62) or "No active municipalities"
            for group in groups
        ]

        group_lines = sum(
            text.count("\n") + 1.5
            for text in group_text
        )

        grid = slot.subgridspec(
            1,
            2,

            width_ratios=[1, 1.45],
            wspace      =0.08     ,
        )

        axis = basemap(grid[0, 0], f"Max-{len(best)}-Cut · {case.summary['max_p_cut_fraction_cut']:.1%} cut")

        key = figure.add_subplot(grid[0, 1])

        key.set_axis_off()
        key.set_title   ("Cut groups · ★ selected in solution 1", fontsize=12, fontweight="bold", loc="left")

        line   = 0
        colors = _group_palette(len(best))

        for g, (group, text, color) in enumerate(zip(groups, group_text, colors, strict=True), 1):
            highlight(axis, group, color)

            y = 1 - line / group_lines

            key.text(
                0,
                y,

                f"G{g}",

                fontsize  =10           ,
                va        ="top"        ,
                fontweight="bold"       ,
                transform =key.transAxes,

                bbox=dict(
                    boxstyle ="round,pad=0.18",
                    edgecolor="none"          ,
                    facecolor=color           ,
                    alpha    =0.7             ,
                ),
            )

            key.text(0.09, y, text, va="top", fontsize=10, transform=key.transAxes)

            line += text.count("\n") + 1.5

        return max(3.4, 0.19 * group_lines + 0.7)

    communities = [
        group
        for group in case.structure.communities
        if  len(group) > 1
    ]

    def draw_communities(slot):
        if not communities:
            message = figure.add_subplot(slot)

            message.set_axis_off()

            message.text(
                0.5,
                0.5,

                "No non-singleton communities",

                ha       ="center"         ,
                transform=message.transAxes,
            )

            return 0.6

        wrap_width = min(85, max(20, int(9 * figure.get_figwidth() / len(communities))))

        axes, height = map_row(
            slot,

            [
                f"Community {i} · {len(group)} municipalities"
                for i, group in enumerate(communities, 1)
            ],

            [
                member_names(group, wrap_width)
                for group in communities
            ],
        )

        for axis, group, color in zip(axes, communities, _group_palette(len(communities)), strict=True):
            highlight(axis, group, color)

        return height

    title    = f"{case.scenario} · {len(best)} stations"
    elite    = f"Elite memory: {case.summary['elite_size']:,} solutions"
    marks    =  "Rings and ★ identify stations in the best solution."
    core_key =  "Orange marks newly included municipalities."

    if panel is None:
        layout = figure   .add_gridspec(4, 1, left=0.025, right=0.975, hspace=0.13)
        middle = layout[2].subgridspec (1, 2, width_ratios=[1, 2.45] , wspace=0.08)

        heights = [
            draw_solutions(layout[0]),
            draw_cores    (layout[1]),

            max(
                draw_dense(middle[0]),
                draw_cut  (middle[1]),
            ),

            draw_communities(layout[3]),
        ]

        layout.set_height_ratios(heights)

        width  = 16
        height = sum(heights) * 1.12 + 1.0

        title += f" · {len(points)} candidates · {elite}"
        note   = f"Stars mark open stations. {marks} {core_key}"
    else:
        panels = {
            "best_solutions"   : (draw_solutions  , 16                                   , f"{elite}. Stars mark open stations."         ),
            "k_cores"          : (draw_cores      , 15                                   , f"{marks} {core_key}"                         ),
            "densest_subgraph" : (draw_dense      , 6                                    , marks                                         ),
            "max_k_cut"        : (draw_cut        , 11                                   , f"{marks} Gray points have no incident edges."),
            "communities"      : (draw_communities, min(16, max(7, 5 * len(communities))), marks                                         ),
        }

        draw, width, note = panels[panel]

        figure.set_figwidth(width)

        slot = figure.add_gridspec(
            1,
            1,

            left =0.035,
            right=0.965,
        )[0]

        height = draw(slot) + 1.25

        title += f" · {CNES_PANELS[panel]}"

    figure.set_size_inches(width                , height              )
    figure.subplots_adjust(top=1 - 1.15 / height, bottom=0.18 / height)

    figure.suptitle(title, y=1 - 0.12 / height, fontsize=18)

    figure.text(
        0.5              ,
        1 - 0.48 / height,
        note             ,

        ha      ="center",
        va      ="top"   ,
        fontsize=10      ,
    )

    return figure

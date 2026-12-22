"""Geographic views of p-median solutions and their elite co-occurrence graphs"""

import json

from pathlib   import Path
from math      import floor
from functools import cache

import numpy    as np
import networkx as nx

from matplotlib.figure      import Figure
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


def plot_cnes_summary(case, rows, names, centroids, rings) -> Figure:
    """Map demand assignments and candidate memberships on the same Brazil mesh"""

    figure = Figure(figsize=(15, 10), layout="constrained")
    axes   = figure.subplots(2 , 3 ).ravel()

    solution, core, dense, cut, community, key = axes

    for axis in axes[:-1]:
        axis.add_collection(
            PolyCollection(
                rings,

                facecolors="#faf8f0",
                edgecolors="#abb2b5",

                zorder    =0   ,
                linewidths=0.55,
            )
        )

        axis.autoscale_view()
        axis.set_aspect    ("equal")
        axis.set_axis_off  ()

    instance = case.instance
    points   = np.array([centroids[code] for code in instance.candidates])
    origins  = np.array([centroids[code] for code in instance.origins   ])
    best     = case.best

    palette = facility_palette(len(best))

    draw_assignments(
        solution          ,
        origins           ,
        instance.distances,
        best              ,

        facility_coordinates=points ,
        palette             =palette,
    )

    solution.set_title(f"Nearest open station · {case.summary['weighted_mean_km']:.1f} km mean")

    for axis in (core, dense, cut, community):
        axis.scatter(*points      .T, s=11, color     ="#a4adb2",                      edgecolors="none"             )
        axis.scatter(*points[best].T, s=80, linewidths=1.1        , facecolors="none", edgecolors="#17212f", zorder=4)

    levels = np.array([row["core_number"] for row in rows])
    active = levels > 0

    colors = core.scatter(
        *points[active].T,

        c         =levels[active],
        edgecolors="none"   ,
        cmap      ="viridis",
        vmin      =0        ,
        s         =23       ,
    )

    figure.colorbar(
        colors,

        ax    =core,
        shrink=0.65,
        ticks =MaxNLocator(integer=True, nbins=5),
    )

    core.set_title(f"Core number · maximum {levels.max()}")

    dense.scatter(
        *points[sorted(case.structure.dense)].T,

        s         =28    ,
        edgecolors="none",
        color     ="#c65219",
    )

    dense.set_title(f"Densest subgraph · {len(case.structure.dense)} candidates")

    for axis, field, title in (
        (cut      , "cut_group", f"Max-{len(best)}-Cut"     ),
        (community, "community", "Non-singleton communities"),
    ):
        labels  = np.array([row[field] or 0 for row in rows])
        members = labels > 0

        if members.any():
            count = int(labels.max())

            colors = axis.scatter(
                *points[members].T,

                c         =labels[members],
                s         =25             ,
                edgecolors="none"         ,

                cmap=ListedColormap(facility_palette(count    )             ),
                norm=BoundaryNorm  (np.arange       (count + 1) + 0.5, count),
            )

            figure.colorbar(colors, ax=axis, shrink=0.65, ticks=np.arange(1, count + 1))

        axis.set_title(title)

    key.set_axis_off()
    key.set_title   ("Open stations and their catchments", loc="left")

    for i, node in enumerate(best):
        y = 0.95 - i * min(0.085, 0.87 / len(best))

        key.scatter(
            0.03,
            y   ,

            marker   ="*",
            s        =120,
            color    =palette[i]   ,
            edgecolor="#17212f"  ,
            transform=key.transAxes,
        )

        key.text(0.09, y, names[instance.candidates[node]], va="center", transform=key.transAxes)

    figure.suptitle (f"{case.scenario} · {len(best)} stations · {len(points)} eligible municipalities"             )
    figure.supxlabel("Gray points have core number zero, are outside the dense subgraph, or have no group label.\n", fontsize=9)

    return figure

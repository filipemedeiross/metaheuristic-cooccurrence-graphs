"""Demand-weighted p-median experiments on CNES municipal candidates"""

import csv
import xopt

from pathlib     import Path
from dataclasses import dataclass
from pymedian    import solve_pmedian

import numpy as np

from .interpretability import GraphStructure, analyze_structure
from .cooccurrence     import (
    build_cooccurrence_graph,
    cooccurrence_matrix     ,
    select_elite_memory     ,
)


@dataclass
class MunicipalInstance:
    origins   : list[str]
    demand    : np.ndarray
    existing  : set [str]
    candidates: list[str]
    distances : np.ndarray


def read_instance(path: Path) -> MunicipalInstance:
    """Read the ordered IBGE keys and direct candidate distances from CCPMP v2"""

    with path.open(encoding="ascii") as stream:
        def expect(section):
            if stream.readline().strip() != section:
                raise ValueError(f"{path.name}: expected {section}")

        def records(section, count, fields):
            expect(section)

            rows = [
                stream.readline().split()
                for _ in range(count)
            ]

            if any(
                    len(row   ) != fields or
                    len(row[0]) != 7      or
                not     row[0].isdigit()
                for row in rows
            ):
                raise ValueError(f"Invalid municipal record in {section}")

            if len({row[0] for row in rows}) != count:
                raise ValueError(f"Repeated IBGE code in {section}")

            return rows

        expect("CCPMP 2")

        n, e, m    = map    (int      , stream.readline().split())
        quantities = records("ORIGINS", n, 2)

        origins =          [    code   for code, _     in quantities]
        demand  = np.array([int(value) for _   , value in quantities], dtype=np.int64)

        existing   = {code for  code, _ in records("EXISTING"  , e, 2)}
        candidates = [code for (code,)  in records("CANDIDATES", m, 1)]

        expect("DISTANCES_EXISTING")

        for _ in origins:
            stream.readline()

        expect("DISTANCES_CANDIDATES")

        matrix = np.loadtxt(
            stream,

            dtype=np.int64,
            ndmin=2       ,
        )

    if matrix.shape != (n, m + 1) or not np.array_equal(matrix[:, 0], np.asarray(origins, dtype=int)):
        raise ValueError(f"{path.name}: candidate distance rows must match ORIGINS in order")

    if (matrix[:, 1:] < 0).any() or (demand <= 0).any():
        raise ValueError(f"{path.name}: expected nonnegative kilometres and positive demand")

    return MunicipalInstance(
        origins      ,
        demand       ,
        existing     ,
        candidates   ,
        matrix[:, 1:],
    )


def municipality_names(directory: Path) -> dict[str, str]:
    names = {}

    for filename, key in (
        ("cnes_telesurgery_candidate_municipalities_brazil_202606.csv", "ibge_municipality_code"),
        ("municipal_data_2026_first_half.csv"                         , "municipality_code"     ),
    ):
        with (directory / filename).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                names[row[key]] = f"{row['municipality']} ({row['state']})"

    return names


@dataclass
class Case:
    scenario: str
    instance: MunicipalInstance

    best         : list[int                        ]
    top_solutions: list[tuple[int, tuple[int, ...]]]

    structure: GraphStructure
    summary  : dict


def run_case(
    scenario,
    instance,
    p       ,

    *,

    restarts    ,
    max_iter    ,
    factor      ,
    top_fraction,
    cut_restarts,
    cut_max_iter,
    seed        ,
) -> Case:
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1].")

    costs = instance.demand[:, None] * instance.distances

    summary, details = solve_pmedian(
        xopt.Instance(costs.tolist(), p),

        restarts=restarts,
        max_iter=max_iter,
        factor  =factor  ,
    )

    memory         = details["long_term_memory"]
    solution_costs = {}

    for records, field in (
        (memory            , "facilities"),
        (details["medoids"], "medoids"   ),
        (details["tspmed" ], "facilities"),
    ):
        for record in records:
            selected = np.flatnonzero(record[field])

            if len(selected) != p:
                raise ValueError(f"{scenario}: expected {p} distinct open facilities")

            cost = instance.demand @ instance.distances[:, selected].min(axis=1)
            if cost != record["cost"]:
                raise ValueError(f"{scenario}: NumPy cost {cost} differs from xopt cost {record['cost']}")

            solution_costs[tuple(selected.tolist())] = int(cost)

    if not memory:
        raise ValueError(f"{scenario}: empty long-term memory for p={p}")

    incumbent = tuple(
        sorted(
            i - 1
            for i in summary["tspmed_facilities"]
        )
    )

    ranked = sorted(
        solution_costs,

        key=lambda s: (solution_costs[s], s != incumbent, s),
    )
    top_solutions = [
        (
            solution_costs[sites],
                           sites ,
        )
        for sites in ranked[:5]
    ]

    total_cost, best_sites = top_solutions[0]
    best                   = list(best_sites)

    elite     = select_elite_memory     (memory   , top_fraction)
    adjacency = cooccurrence_matrix     (elite    )
    graph     = build_cooccurrence_graph(adjacency)
    structure = analyze_structure       (
        adjacency,
        graph    ,
        set(best),
        p        ,

        cut_restarts=cut_restarts,
        cut_max_iter=cut_max_iter,
        seed        =seed        ,
    )

    total_demand = int(instance.demand.sum())

    return Case(
        scenario,
        instance,
        best    ,

        top_solutions,
        structure    ,

        {
            "scenario" : scenario,
            "p"        : p       ,

            "origins"    : len(instance.origins   ),
            "candidates" : len(instance.candidates),

            "total_demand"            : total_demand,
            "total_cost_procedure_km" : total_cost  ,
            "weighted_mean_km"        : total_cost / total_demand,

            "memory_size"  : len(memory      ),
            "elite_size"   : len(elite.costs ),
            "elite_cutoff" : int(elite.cutoff),

            "cooccurrence_edges"        : graph.number_of_edges(  ),
            "cooccurrence_total_weight" : int(adjacency.sum() // 2),

            "nontrivial_communities" : sum(
                len(group) > 1
                for group in structure.communities
            ),

            **structure.metrics,
        }
    )


def candidate_rows(case: Case, names: dict[str, str]) -> list[dict]:
    structure = case.structure

    community = {
        node : number
        for number, members in enumerate(
            (
                g
                for     g  in structure.communities
                if  len(g) > 1
            ),
            1,
        )
        for node in members
    }

    return [
        {
            "scenario" :     case.scenario ,
            "p"        : len(case.best    ),

            "ibge"         :       code ,
            "municipality" : names[code],

            "selected"          : i    in case.best             ,
            "existing_provider" : code in case.instance.existing,

            "core_number"      : structure.core_numbers[i],
            "maximum_core"     : i in structure.core ,
            "densest_subgraph" : i in structure.dense,

            "cut_group" : (
                int( structure.cut_labels  [i]) + 1
                if   structure.core_numbers[i]
                else None
            ),

            "community" : community.get(i),
        }
        for i, code in enumerate(case.instance.candidates)
    ]


def assignment_rows(case: Case, names: dict[str, str]) -> list[dict]:
    """Assign tied origins to the first open station in IBGE order, as on the map"""

    data     =          case.instance
    selected = np.array(case.best)

    nearest = selected[data.distances[:, selected].argmin(axis=1)]

    rows = []
    for i, j in enumerate(nearest):
        origin  = data.origins   [i]
        station = data.candidates[j]

        rows.append({
            "scenario" : case.scenario,
            "p"        : len(selected),

            "origin_ibge"  : origin ,
            "origin"       : names[origin ],
            "demand"       : int(data.demand   [i]   ),
            "station_ibge" : station,
            "station"      : names[station],
            "distance_km"  : int(data.distances[i, j]),
        })

    return rows

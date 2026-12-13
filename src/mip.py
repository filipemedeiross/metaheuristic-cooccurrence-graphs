"""Exact p-median optimization on a matrix of client-to-facility distances"""

from math            import isclose
from collections.abc import Sequence
from numpy.typing    import ArrayLike
from dataclasses     import dataclass
from time            import perf_counter

import highspy

import numpy as np


@dataclass(frozen=True)
class MipResult:
    status: str

    objective_value: float | None
    facilities     : tuple[int, ...]

    model_build_seconds: float
    solve_seconds      : float


def solve_pmedian_mip(
    distances: ArrayLike,
    p        : int      ,

    *,

    time_limit_seconds: float = 60,
    initial_facilities: Sequence[int          ] | None = None,
    allowed_facilities: Sequence[int          ] | None = None,
    partition_groups  : Sequence[Sequence[int]] | None = None,

    fixed_facilities  : Sequence[int]        = ()  ,
    relative_gap      : float         | None = None,
) -> MipResult:
    """Choose p facilities with optional candidate, fixed, and partition restrictions"""

    build_start = perf_counter()

    costs = np.asarray(distances, dtype=float)

    if costs.ndim != 2 or costs.shape[0] != costs.shape[1]:
        raise ValueError("Distances must form a square matrix.")

    n = len(costs)
    p = int(p)

    if not 1 <= p <= n:
        raise ValueError("p must be between 1 and the number of facilities.")

    candidates = tuple(range(n))

    if allowed_facilities is not None:
        candidates = tuple(
            sorted(
                {
                    int(facility)
                    for facility in allowed_facilities
                }
            )
        )

        if len(candidates) < p:
            raise ValueError("The candidate pool must contain at least p facilities."        )

        if candidates[0] < 0 or candidates[-1] >= n:
            raise ValueError("Candidate facility indices must be within the distance matrix.")

        costs = costs[:, candidates]

    column_by_facility = {
        facility : column
        for column, facility in enumerate(candidates)
    }
    candidate_count = len(candidates)

    fixed = {int(facility) for facility in fixed_facilities}
    if len(fixed) > p or not fixed <= column_by_facility.keys():
        raise ValueError("Fixed facilities must be candidates and number at most p.")

    model = highspy.Highs()

    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads"    , 1    )
    model.setOptionValue("time_limit" , float(time_limit_seconds))

    if relative_gap is not None:
        gap_status = model.setOptionValue("mip_rel_gap", relative_gap)

        if gap_status != highspy.HighsStatus.kOk:
            raise ValueError("HiGHS rejected the relative MIP gap.")

    opened = model.addBinaries(candidate_count)

    model.addConstr            (model.qsum(opened) == p       )
    model.changeObjectiveOffset(float(costs.min(axis=1).sum()))

    for facility in sorted(fixed):
        model.addConstr(opened[column_by_facility[facility]] == 1)

    group_columns = []

    if partition_groups is not None:
        if len(partition_groups) != p:
            raise ValueError("There must be p partition groups.")

        for group in partition_groups:
            columns = sorted(
                {
                    column_by_facility[j]
                    for j in group
                    if  j in column_by_facility
                }
            )

            if not columns:
                raise ValueError("Each partition group must contain an available facility.")

            group_columns.append(columns)

            model.addConstr(model.qsum(opened[columns]) == 1)

    start_values = None

    if initial_facilities is not None:
        start_facilities = {int(j) for j in initial_facilities}

        if (
                len(initial_facilities) != p or
                len(start_facilities  ) != p or
            not     start_facilities    <= column_by_facility.keys()
        ):
            raise ValueError("The start must contain p distinct candidate facilities.")

        if not fixed <= start_facilities:
            raise ValueError("The start must contain all fixed facilities.")

        initial = [
            column_by_facility[j]
            for j in start_facilities
        ]

        if any(len(set(initial).intersection(columns)) != 1 for columns in group_columns):
            raise ValueError("The start must contain one facility from each partition group.")

        start_values = [0.0] * candidate_count
        for j in initial:
            start_values[j] = 1.0

    for row in costs:
        nearest = np.argsort(row)[: candidate_count - p + 1]

        levels, first = np.unique(row[nearest], return_index=True)

        if len(levels) == 1:
            continue

        uncovered = model.addVariables(len(levels) - 1, ub=1, obj=np.diff(levels).tolist())
        previous  = 1

        for z, left, right in zip(uncovered, first[:-1], first[1:]):
            at_level = opened[nearest[left:right]]

            model.addConstr(z + model.qsum(at_level) >= previous)

            previous = z

        if start_values is not None:
            start_values.extend((levels[:-1] < row[initial].min()).tolist())

    if start_values is not None:
        start = highspy.HighsSolution()

        start.col_value = start_values
        if model.setSolution(start) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS rejected the initial solution.")

    solve_start   = perf_counter()
    build_seconds = solve_start - build_start

    run_status    = model.run   ()
    solve_seconds = perf_counter() - solve_start

    status = model.getModelStatus()
    if run_status == highspy.HighsStatus.kError:
        raise RuntimeError(f"HiGHS failed with status {model.modelStatusToString(status)}.")

    facilities = ()
    objective  = None

    if model.getInfo().primal_solution_status == highspy.kSolutionStatusFeasible:
        values = model.getSolution().col_value[:candidate_count]

        selected = tuple(
            j
            for j, value in enumerate(values)
            if  value > 0.5
        )

        if len(selected) != p:
            raise ValueError("HiGHS did not select exactly p facilities.")

        facilities = tuple(candidates[j] for j in selected     )
        objective  = float(costs[:, selected].min(axis=1).sum())

        if not fixed <= set(facilities):
            raise ValueError("HiGHS did not open all fixed facilities.")

        if not isclose(objective, model.getObjectiveValue(), rel_tol=1e-9, abs_tol=1e-4):
            raise ValueError("HiGHS objective differs from the cost of the open facilities.")

    label = model.modelStatusToString(status).upper().replace(" ", "_")

    if facilities and status != highspy.HighsModelStatus.kOptimal:
        label = "FEASIBLE"

    return MipResult(label, objective, facilities, build_seconds, solve_seconds)

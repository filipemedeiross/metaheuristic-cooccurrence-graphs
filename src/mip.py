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

    time_limit_seconds: float                = 60  ,
    initial_facilities: Sequence[int] | None = None,
) -> MipResult:
    """Choose p facilities to minimize total distance, using zero-based indices"""

    build_start = perf_counter()

    costs = np.asarray(distances, dtype=float)

    if costs.ndim != 2 or costs.shape[0] != costs.shape[1]:
        raise ValueError("Distances must form a square matrix.")

    n = len(costs)
    p = int(p)

    if not 1 <= p <= n:
        raise ValueError("p must be between 1 and the number of facilities.")

    model = highspy.Highs()

    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads"    , 1    )
    model.setOptionValue("time_limit" , float(time_limit_seconds))

    opened = model.addBinaries(n)

    model.addConstr            (model.qsum(opened) == p       )
    model.changeObjectiveOffset(float(costs.min(axis=1).sum()))

    start_values = None

    if initial_facilities is not None:
        initial = [int(j) for j in initial_facilities]

        if len(initial) != p or len(set(initial)) != p or min(initial) < 0 or max(initial) >= n:
            raise ValueError("The start must contain p distinct, zero-based facility indices.")

        start_values = [0.0] * n
        for j in initial:
            start_values[j] = 1.0

    for row in costs:
        nearest = np.argsort(row)[: n - p + 1]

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
        values = model.getSolution().col_value[:n]

        facilities = tuple(
            j
            for j, value in enumerate(values)
            if  value > 0.5
        )

        objective = float(costs[:, facilities].min(axis=1).sum())

        if not isclose(objective, model.getObjectiveValue(), rel_tol=1e-9, abs_tol=1e-4):
            raise ValueError("HiGHS objective differs from the cost of the open facilities.")

    label = model.modelStatusToString(status).upper().replace(" ", "_")

    if facilities and status != highspy.HighsModelStatus.kOptimal:
        label = "FEASIBLE"

    return MipResult(label, objective, facilities, build_seconds, solve_seconds)

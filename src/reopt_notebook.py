"""Shared configuration and result tables for the reoptimization notebooks"""

import os

import marimo as mo

from .reopt_candidates import ReoptSearchSettings
from .reopt_experiment import ReoptimizationSettings
from .facility_removal import FacilityRemovalSettings


def _search_options(prefix: str) -> dict:
    defaults = ReoptSearchSettings()

    return {
        "restarts" : int  (os.getenv(f"{prefix}_META_RESTARTS", defaults.restarts)),
        "max_iter" : int  (os.getenv(f"{prefix}_META_MAX_ITER", defaults.max_iter)),
        "factor"   : float(os.getenv(f"{prefix}_META_FACTOR"  , defaults.factor  )),

        "top_fraction" : float(os.getenv(f"{prefix}_TOP_FRACTION"      , defaults.top_fraction)),
        "cut_restarts" : int  (os.getenv(f"{prefix}_MAX_P_CUT_RESTARTS", defaults.cut_restarts)),
        "cut_max_iter" : int  (os.getenv(f"{prefix}_MAX_P_CUT_MAX_ITER", defaults.cut_max_iter)),
        "seed"         : int  (os.getenv(f"{prefix}_GLOBAL_SEED"       , defaults.seed        )),
    }


def settings_from_environment() -> ReoptimizationSettings:
    defaults = ReoptimizationSettings()

    return ReoptimizationSettings(
        **_search_options("REOPT"),

        perturbation_delta=float(os.getenv("REOPT_PERTURBATION_DELTA", defaults.perturbation_delta)),
        affected_fraction =defaults.affected_fraction,
        time_limit_seconds=float(os.getenv("REOPT_TIME_LIMIT_SECONDS", "300"                      )),
    )


def facility_removal_settings_from_environment() -> FacilityRemovalSettings:
    defaults = FacilityRemovalSettings()

    return FacilityRemovalSettings(
        **_search_options("FACREM"),

        exact_time_limit_seconds =float(os.getenv("FACREM_EXACT_TIME_LIMIT_SECONDS" , defaults.exact_time_limit_seconds )),
        reopt_time_limit_seconds =float(os.getenv("FACREM_REOPT_TIME_LIMIT_SECONDS" , defaults.reopt_time_limit_seconds )),
        removed_facility_position=int  (os.getenv("FACREM_REMOVED_FACILITY_POSITION", defaults.removed_facility_position)),
    )


def result_tables(
    rows     : list[dict],
    aggregate: list[dict],
    by_group : list[dict] | None = None,
):
    tables = {}

    for label, data in (
        ("By variant"             , aggregate),
        ("By class and variant"   , by_group ),
        ("By instance and variant", rows     ),
    ):
        if data is None:
            continue

        columns = list(data[0])

        if "error_message" in columns and not any(row["error_message"] for row in data):
            columns.remove("error_message")

        tables[label] = mo.ui.table(
            data,

            selection      =None   ,
            page_size      =10     ,
            visible_columns=columns,
            format_mapping ={
                column : "{:.3f}"
                for column in columns
                if  any(isinstance(row[column], float) for row in data)
            },
        )

    return mo.ui.tabs(tables)

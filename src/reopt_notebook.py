"""Shared configuration and result tables for the reoptimization notebooks"""

import os

import marimo as mo

from .or_reopt_experiment import ReoptimizationSettings


def settings_from_environment() -> ReoptimizationSettings:
    defaults = ReoptimizationSettings()

    return ReoptimizationSettings(
        restarts=int  (os.getenv("REOPT_META_RESTARTS", defaults.restarts)),
        max_iter=int  (os.getenv("REOPT_META_MAX_ITER", defaults.max_iter)),
        factor  =float(os.getenv("REOPT_META_FACTOR"  , defaults.factor  )),

        top_fraction=float(os.getenv("REOPT_TOP_FRACTION"      , defaults.top_fraction)),
        cut_restarts=int  (os.getenv("REOPT_MAX_P_CUT_RESTARTS", defaults.cut_restarts)),
        cut_max_iter=int  (os.getenv("REOPT_MAX_P_CUT_MAX_ITER", defaults.cut_max_iter)),
        seed        =int  (os.getenv("REOPT_GLOBAL_SEED"       , defaults.seed        )),

        perturbation_delta=float(os.getenv("REOPT_PERTURBATION_DELTA", defaults.perturbation_delta)),
        affected_fraction =defaults.affected_fraction,
        time_limit_seconds=float(os.getenv("REOPT_TIME_LIMIT_SECONDS", "300"                      )),
    )


def result_tables(rows: list[dict], aggregate: list[dict]):
    tables = {}

    for label, data in (
        ("By variant"             , aggregate),
        ("By instance and variant", rows     ),
    ):
        columns = list(data[0])

        if "error_message" in columns and not any(row["error_message"] for row in data):
            columns.remove("error_message")

        tables[label] = mo.ui.table(
            data,

            selection      =None   ,
            page_size      =10     ,
            visible_columns=columns,
            format_mapping ={
                column: "{:.3f}"
                for column in columns
                if  any(isinstance(row[column], float) for row in data)
            },
        )

    return mo.ui.tabs(tables)

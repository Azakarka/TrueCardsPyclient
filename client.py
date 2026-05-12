"""Thin wrapper around the ydb Python SDK to run EXPLAIN/exec queries."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import ydb

logger = logging.getLogger(__name__)
from ydb.retries import RetrySettings
from ydb.query.base import QueryExecMode, QueryStatsMode
from enum import Enum

from settings import EXEC_TIMEOUT_MINS, TRUE_CARDS_TIMEOUT_MINS, EXPLAIN_TIMEOUT_MINS

if TYPE_CHECKING:
    from hints import CardHint

ENDPOINT = "grpc://localhost:31001"
DATABASE = "/Root/local"

SECS_IN_MINUTE = 60

_EXPLAIN_PRAGMAS = 'PRAGMA kikimr.OptTrueCardinalities = "true";\n'


@dataclass
class ExplainResult:
    query_name: str | None
    plan: dict | None
    query_ast: str | None
    success: bool
    exception: str | None

    def merge(self, other: ExplainResult) -> ExplainResult:
        if self.query_name != other.query_name:
            raise ValueError(
                f"Cannot merge results from different queries '{self.query_name}' and '{other.query_name}'"
            )
        if self.success and not other.success:
            return self

        return ExplainResult(
            query_name=other.query_name,
            plan=(
                self.plan | other.plan
                if self.plan is not None and other.plan is not None
                else other.plan
            ),
            query_ast=other.query_ast,
            success=other.success,
            exception=other.exception,
        )


@dataclass
class ExecResult:
    plan: dict
    total_duration_us: int
    total_cpu_time_us: int


def create_callee(yql, exec_mode: QueryExecMode | None, timeout_secs):
    def callee(session: ydb.QuerySession):
        settings = ydb.BaseRequestSettings()
        settings = settings.with_timeout(timeout_secs)
        settings = settings.with_operation_timeout(timeout_secs)
        tx = session.transaction()
        stream = tx.execute(
            yql,
            settings=settings,
            exec_mode=exec_mode,
            stats_mode=QueryStatsMode.PROFILE,
        )
        for _ in stream:
            pass
        stats = tx.last_query_stats
        success = True
        if stats is None or not stats.query_plan:
            raise RuntimeError(f"got empty plan for")
        return stats, success

    return callee


class YdbClient:
    def __init__(self, endpoint: str = ENDPOINT, database: str = DATABASE):
        self._driver = ydb.Driver(
            ydb.DriverConfig(endpoint=endpoint, database=database)
        )
        self._driver.wait(timeout=600, fail_fast=True)
        self._pool = ydb.QuerySessionPool(self._driver)

    def close(self) -> None:
        self._pool.stop()
        self._driver.stop()

    def __enter__(self) -> "YdbClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def explain(
        self, query_name: str, sql: str, hints: list[CardHint]
    ) -> ExplainResult:
        from hints import build_hints_pragma

        # FIXME timeout is a current work-around
        yql = (
            _EXPLAIN_PRAGMAS
            + f'PRAGMA kikimr.TrueCardsTimeoutSec = "0";\n'
            + build_hints_pragma(hints)
            + sql
        )
        stats, success = self._pool.retry_operation_sync(
            create_callee(
                yql,
                QueryExecMode.EXPLAIN,
                timeout_secs=EXPLAIN_TIMEOUT_MINS * SECS_IN_MINUTE,
            ),
            retry_settings=RetrySettings(max_retries=0),
        )
        return ExplainResult(
            query_name=query_name,
            plan=json.loads(stats.query_plan),
            query_ast=stats.query_ast or "",
            success=success,
            exception=None,
        )

    def collect_true_cards(
        self,
        query_name: str,
        sql_path: str,
        hints: list[CardHint],
        concurrency: int | None = None,
    ) -> ExplainResult:
        from hints import build_hints_pragma

        concurrency_pragma = (
            f'PRAGMA kikimr.TrueCardinalitiesConcurrency = "{int(concurrency)}";\n'
            if concurrency is not None
            else ""
        )
        yql = (
            _EXPLAIN_PRAGMAS
            + f'PRAGMA kikimr.TrueCardsTimeoutSec = "{TRUE_CARDS_TIMEOUT_MINS * SECS_IN_MINUTE}";\n'
            + concurrency_pragma
            + build_hints_pragma(hints)
            + sql_path
        )

        retry_settings = RetrySettings(max_retries=0)
        stats, success = self._pool.retry_operation_sync(
            create_callee(
                yql,
                QueryExecMode.EXPLAIN,
                (TRUE_CARDS_TIMEOUT_MINS + 10) * SECS_IN_MINUTE,
            ),
            retry_settings=retry_settings,
        )
        return ExplainResult(
            query_name=query_name,
            plan=json.loads(stats.query_plan),
            query_ast=stats.query_ast or "",
            success=success,
            exception=None,
        )

    def exec(self, yql: str):
        t0 = time.perf_counter()
        results, _ = self._pool.retry_operation_sync(
            create_callee(yql, None, timeout_secs=EXEC_TIMEOUT_MINS * SECS_IN_MINUTE),
            retry_settings=RetrySettings(max_retries=0),
        )
        execResult = ExecResult(
            plan=json.loads(results.query_plan),
            total_duration_us=results.total_duration_us,
            total_cpu_time_us=results.total_cpu_time_us,
        )
        passed = (time.perf_counter() - t0) * 1000
        statsDuration = execResult.total_duration_us / 1000
        if abs(statsDuration - passed) > 10 * 1000:  # 10s
            logger.warning(
                "huge diff: statsDuration=%sms, passed=%sms", statsDuration, passed
            )
        return execResult

    def exec_with_hints(self, sql_path: Path, hints: list[CardHint]):
        from hints import build_hints_pragma

        if len(hints) > 0:
            yql = build_hints_pragma(hints) + sql_path.read_text()
        else:
            yql = sql_path.read_text()
        return self.exec(yql)

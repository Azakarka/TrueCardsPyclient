from pathlib import Path

from .base_provider import BaseProvider

from hints import CardHint
from stats import ExecResult
from dataclasses import dataclass, field

from settings import (
    MIN_EXEC_PROVIDERS_EXEC_TIMES,
    MAX_EXEC_PROVIDERS_EXEC_TIMES,
    EXEC_PROVIDERS_MINUTES_BUDGET,
)

import logging
import time

logger = logging.getLogger(__name__)


class ExecProvider(BaseProvider):

    def __init__(self, client, working_dir, quick_mode):
        super().__init__(client=client, working_dir=working_dir, quick_mode=quick_mode)

    @dataclass
    class CacheKey:
        query_name: str
        hints: list[CardHint] | None

    @dataclass
    class State:
        tried: bool = False
        results: list[ExecResult] = field(default_factory=list)
        error: str | None = None

        def merge(self, other: "ExecProvider.State") -> "ExecProvider.State":
            self.tried = self.tried and other.tried
            self.results.extend(other.results)
            self.error = self.error or other.error
            return self

    KEY_TYPE = CacheKey
    STATE_TYPE = State

    def _do_request_single(self, query_name, sql: Path, hints: list[CardHint]) -> State:
        try:
            logger.info(
                "query %s exec with %d hints", query_name, len(hints) if hints else 0
            )
            t0 = time.time()
            exec_result = self.client.exec_with_hints(sql, hints)
            logger.info(
                "query %s exec done in %.2f seconds", query_name, time.time() - t0
            )
            return self.State(tried=True, results=[exec_result], error=None)
        except Exception as e:
            logger.exception("query %s exec failed", query_name)
            return self.State(tried=True, results=[], error=repr(e))

    def _get_state(self, query_name, hints: list[CardHint]) -> State | None:
        return self.load_from_cache(self.CacheKey(query_name, hints))

    def _do_request(
        self, state: State | None, query_name, sql: Path, hints: list[CardHint]
    ) -> State | None:
        if self.quick_mode:
            return None
        if state is None:
            state = self._do_request_single(query_name, sql, hints)
        for _ in range(MIN_EXEC_PROVIDERS_EXEC_TIMES - len(state.results)):
            res = self._do_request_single(query_name, sql, hints)
            state = state.merge(res)
            if res.error is not None:
                return res
        for _ in range(MAX_EXEC_PROVIDERS_EXEC_TIMES - len(state.results)):
            cumulative_time_taken = (
                sum([r.total_duration_us for r in state.results]) / 1000 / 1000
            )
            if cumulative_time_taken > EXEC_PROVIDERS_MINUTES_BUDGET * 60:
                return state
            res = self._do_request_single(query_name, sql, hints)
            state = state.merge(res)
            if res.error is not None:
                return res

        state.results = sorted(state.results, key=lambda x: x.total_duration_us)
        return state

    def _get_state_or_request(
        self, query_name, sql: Path, hints: list[CardHint]
    ) -> State | None:
        assert 1 <= MIN_EXEC_PROVIDERS_EXEC_TIMES <= MAX_EXEC_PROVIDERS_EXEC_TIMES

        state = self._get_state(query_name, hints)
        if state and state.error is not None:
            return None
        if state and len(state.results) >= MIN_EXEC_PROVIDERS_EXEC_TIMES:
            return state
        state = self._do_request(state, query_name, sql, hints)
        if state:
            logger.info(
                "query %s exec done with %d results", query_name, len(state.results)
            )
            self.save_to_cache(self.CacheKey(query_name, hints), state)
            return state
        return None

    def get_multiple_results(self, query_name, sql: Path, hints: list[CardHint]):
        state = self._get_state_or_request(query_name, sql, hints)
        if state is None:
            return []
        if state.results is not None:
            return state.results
        logger.warning("query %s exec failed", query_name)
        return []

    def get_single_result(
        self, query_name, sql: Path, hints: list[CardHint]
    ) -> ExecResult | None:
        res = self.get_multiple_results(query_name, sql, hints)
        if len(res) == 0:
            return None
        return res[len(res) // 2]

    def invalidate_cache(self, query_name):
        count = 0
        for key, _ in self.find_by_lambda(lambda key: key.query_name == query_name):
            self.delete_from_cache(key)
            count += 1
        logger.info("invalidated %d caches for query %s", count, query_name)

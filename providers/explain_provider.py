from dataclasses import asdict

from .base_provider import BaseProvider

from hints import CardHint, extract_hints
from client import ExplainResult

from dataclasses import dataclass

import time
import logging

logger = logging.getLogger(__name__)


class ExplainProvider(BaseProvider):
    def __init__(self, client, working_dir, quick_mode):
        super().__init__(client=client, working_dir=working_dir, quick_mode=quick_mode)

    @dataclass
    class State:
        hints: list[CardHint]
        plan: dict | None

    @dataclass
    class CacheKey:
        query_name: str
        hints: list[CardHint]
        sql: str

    KEY_TYPE = CacheKey
    STATE_TYPE = State

    def _get_state(self, query_name, sql, hints: list[CardHint]) -> State | None:
        return super().load_from_cache(
            ExplainProvider.CacheKey(query_name=query_name, hints=hints, sql=sql),
        )

    def _do_request(self, query_name, sql: str, hints: list[CardHint]) -> State | None:
        if self.quick_mode:
            return None
        try:
            t0 = time.perf_counter()
            explain_res: ExplainResult = self.client.explain(query_name, sql, hints)
            elapsed = time.perf_counter() - t0
            if explain_res.success:
                logger.info(
                    "query %s succeeded in %d seconds", query_name, int(elapsed)
                )
            else:
                logger.warning(
                    "query %s failed in %d seconds", query_name, int(elapsed)
                )
        except Exception as e:
            logger.info("query %s failed, sql %s, hints: %s", query_name, sql, hints)
            logger.exception("query %s raised", query_name)
            explain_res = ExplainResult(
                success=False,
                exception=str(e),
                query_name=None,
                plan=None,
                query_ast=None,
            )

        if not explain_res.success or not explain_res.plan:
            return None
        all_hints = extract_hints(explain_res.plan)

        state = ExplainProvider.State(hints=all_hints, plan=explain_res.plan)
        if len(all_hints) != 0:
            logger.info("saving %d hints", len(all_hints))
            self.save_to_cache(
                self.CacheKey(query_name=query_name, hints=hints, sql=sql),
                state,
            )
        return state

    def _get_state_or_request(self, query_name, sql, hints: list[CardHint]):
        return self._get_state(query_name, sql, hints) or self._do_request(
            query_name, sql, hints
        )

    def get_plan(self, query_name, sql, hints: list[CardHint]) -> dict | None:
        state = self._get_state_or_request(query_name, sql, hints)
        if state is not None:
            return state.plan
        return None

    def run_query(
        self, query_name: str, sql: str, hints: list[CardHint]
    ) -> list[CardHint] | None:
        state = self._get_state_or_request(query_name, sql, hints)
        if state is not None:
            return state.hints
        return None

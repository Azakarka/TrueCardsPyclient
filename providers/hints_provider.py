from dataclasses import asdict
from pathlib import Path

from .base_provider import BaseProvider

from hints import CardHint, extract_hints, filter_ok_hints, enrich_with_true_cards
from client import ExplainResult

from dataclasses import dataclass

from settings import TRUE_CARDS_CONCURRENCY

import time
import logging

logger = logging.getLogger(__name__)


class HintsProvider(BaseProvider):

    def __init__(self, client, working_dir, quick_mode):
        super().__init__(client=client, working_dir=working_dir, quick_mode=quick_mode)

    @dataclass
    class State:
        hints: list[CardHint]
        retried_already: bool | None

    @dataclass
    class CacheKey:
        query_name: str

    KEY_TYPE = CacheKey
    STATE_TYPE = State

    def _get_state(self, query_name) -> State | None:
        return super().load_from_cache(
            HintsProvider.CacheKey(query_name=query_name)
        )

    def run_query(
        self, query_name, sql: Path, concurrency: int | None = None
    ) -> list[CardHint] | None:
        state = self._get_state(query_name)
        if state is None:
            logger.debug("no cached hints for query %s", query_name)
            cached_hints = None
        else:
            cached_hints = state.hints
            logger.debug(
                "cached ok hints for query %d", len(filter_ok_hints(cached_hints))
            )
            if (
                state.retried_already is not None
                and state.retried_already
                or len(filter_ok_hints(cached_hints)) == len(cached_hints)
            ):
                return filter_ok_hints(cached_hints)

        if self.quick_mode:
            return None
        logger.info(
            "running query %s with hints progress %.2f",
            query_name,
            (
                0
                if cached_hints is None
                else len(filter_ok_hints(cached_hints)) / len(cached_hints)
            ),
        )

        try:
            t0 = time.perf_counter()
            explain_res = self.client.collect_true_cards(
                sql.stem,
                sql.read_text(),
                filter_ok_hints(cached_hints or []),
                concurrency=concurrency or TRUE_CARDS_CONCURRENCY,
            )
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
            logger.exception("query %s raised", query_name)
            explain_res = ExplainResult(
                success=False,
                exception=str(e),
                query_name=None,
                plan=None,
                query_ast=None,
            )

        if not explain_res.success or not explain_res.plan:
            return cached_hints

        cached_hints = cached_hints or []
        hints = cached_hints.copy()
        if explain_res.success:
            new_hints = extract_hints(explain_res.plan)
            for hint in new_hints:
                found = False
                for i, cached_hint in enumerate(cached_hints):
                    if hint.labels == cached_hint.labels:
                        hints[i] = hint
                        found = True
                        break
                if not found:
                    hints.append(hint)

        if len(hints) != 0:
            logger.info(
                "saving %d hints with %d good ones",
                len(hints),
                len(filter_ok_hints(hints)),
            )
            is_retry = state is not None and state.hints == hints
            self.save_to_cache(
                self.CacheKey(query_name=query_name),
                HintsProvider.State(hints=hints, retried_already=is_retry),
            )

        return filter_ok_hints(hints)

    def invalidate_cached_one_table_hints(self, query_name: str):
        state = self._get_state(query_name)
        if state is None:
            logger.warning("no cached hints for query %s", query_name)
            return
        logger.info("invalidating one table cached hints for query %s", query_name)
        for hint in state.hints:
            if len(hint.labels) == 1:
                hint.t_rows = 0.0
        self.save_to_cache(
            self.CacheKey(query_name=query_name),
            HintsProvider.State(
                hints=state.hints, retried_already=state.retried_already
            ),
        )

    def invalidate_broken_ecost(self, query_name: str, ecost_hints: list[CardHint]):
        state = self._get_state(query_name)
        if state is None:
            logger.warning("no cached hints for query %s", query_name)
            return
        has_unsorted_labels = False
        for hint in state.hints:
            if hint.labels != sorted(hint.labels):
                has_unsorted_labels = True
                hint.labels = sorted(hint.labels)
        if has_unsorted_labels:
            logger.warning("unsorted labels for query %s", query_name)

        if len(state.hints) != len(ecost_hints):
            logger.warning(
                "cached hints for query %s have different length than ecost hints; saved_hints %d, ecost_hints %d",
                query_name,
                len(state.hints),
                len(ecost_hints),
            )

        state.hints = enrich_with_true_cards(ecost_hints, filter_ok_hints(state.hints))

        logger.info("ok for %s", query_name)
        self.save_to_cache(
            self.CacheKey(query_name=query_name),
            HintsProvider.State(
                hints=state.hints, retried_already=state.retried_already
            ),
        )

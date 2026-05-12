from .itherory import ITheory

from plot import plot_qerror_by_size_with_expansion
from hints import CardHint, enrich_with_true_cards, filter_ok_hints

import logging

logger = logging.getLogger(__name__)


def _filter_early_injection(hints: list[CardHint], max_size):
    return [hint for hint in hints if len(hint.labels) <= max_size]


class EarlyInjection(ITheory):
    query_stats_by_query_and_size: dict[str, dict[int, list[CardHint]]] = {}

    @classmethod
    def get_name(cls):
        return "EarlyInjection"

    def __init__(self, providers, working_dir):
        super().__init__(providers=providers, working_dir=working_dir)

    def run(self, query_name, sql):
        true_cards = self.providers.hints_provider.run_query(query_name, sql)
        if not true_cards:
            logger.warning("no hints for query %s", query_name)
            return

        needed_range = range(0, 4)
        stats = {}
        for max_size in needed_range:
            filtered_true_cards = _filter_early_injection(true_cards, max_size)
            hints_res = self.providers.explain_provider.run_query(
                query_name, sql.read_text(), hints=filtered_true_cards
            )
            if hints_res is not None:
                stats[max_size] = filter_ok_hints(
                    enrich_with_true_cards(hints_res, true_cards)
                )
            else:
                logger.warning("no hints for query %s", query_name)

        if len(needed_range) == len(stats):
            self.query_stats_by_query_and_size[query_name] = stats

            plot_qerror_by_size_with_expansion(
                {query_name: stats},
                self.working_dir / f"qerror_by_size_{query_name}.png",
            )

    def finish(self):
        logger.info("plotting qerror by size at %s with %d queries", self.working_dir / "qerror_by_size.png", len(self.query_stats_by_query_and_size))
        plot_qerror_by_size_with_expansion(
            self.query_stats_by_query_and_size, self.working_dir / "qerror_by_size.png"
        )

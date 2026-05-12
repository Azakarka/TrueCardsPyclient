from .itherory import ITheory

from plot import plot_barplot_by_query
from hints import CardHint
import json

import logging

logger = logging.getLogger(__name__)


class Coverage(ITheory):
    query_hints: dict[str, tuple[list[CardHint], list[CardHint]]] = {}
    skipped = []
    total = 0

    @classmethod
    def get_name(cls):
        return "Coverage"

    def __init__(self, providers, working_dir):
        super().__init__(providers=providers, working_dir=working_dir)

    def run(self, query_name, sql):
        self.total += 1
        true_cards = self.providers.hints_provider.run_query(query_name, sql)
        if not true_cards:
            self.skipped.append(query_name)
            return
        hints = self.providers.explain_provider.run_query(
            query_name, sql.read_text(), hints=[]
        )
        if not hints:
            self.skipped.append(query_name)
            return
        self.query_hints[query_name] = (hints, true_cards)

    def finish(self):
        hints_coverage_by_query = {}
        for query_name, (hints, true_cards) in self.query_hints.items():
            hints_coverage_by_query[query_name] = len(true_cards) / len(hints)
        plot_barplot_by_query(
            exec_by_query=hints_coverage_by_query,
            out_path=self.working_dir / "hints_coverage.png",
            title="Hints coverage by query",
            xlabels="Query",
            ylabels="Coverage",
            is_sort_ascending=True,
            top=None,
        )

        general_info = {
            "total": self.total,
            "skipped": len(self.skipped),
            "fully_covered": sum(
                1
                for _, (hints, true_cards) in self.query_hints.items()
                if len(true_cards) == len(hints)
            ),
        }
        not_fully_covered_list = []
        for query_name, (hints, true_cards) in self.query_hints.items():
            if len(true_cards) != len(hints):
                not_fully_covered_list.append(
                    {
                        "query_name": query_name,
                        "true_cards": len(true_cards),
                        "hints": len(hints),
                        "coverage:": len(true_cards) / len(hints),
                    }
                )

        verbose_info = {
            "skipped_list": self.skipped,
            "not_fully_covered_list": not_fully_covered_list,
        }
        (self.working_dir / "info.json").write_text(
            json.dumps(
                {
                    "general": general_info,
                    "verbose": verbose_info,
                },
                indent=4,
            )
        )

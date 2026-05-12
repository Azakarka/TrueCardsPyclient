from .itherory import ITheory

from plot import (
    plot_speedup,
    plot_speedup_with_actual_times,
    plot_speedup_worst_times,
    plot_speedup_variance,
)
from stats import ExecResult

import logging

logger = logging.getLogger(__name__)


class NormalExecSpeedup(ITheory):
    all_stats_by_query: dict[str, tuple[list[ExecResult], list[ExecResult]]] = {}
    median_stats_by_query: dict[str, tuple[ExecResult, ExecResult]] = {}

    @classmethod
    def get_name(cls):
        return "NormalExecSpeedup"

    def __init__(self, providers, working_dir):
        super().__init__(providers=providers, working_dir=working_dir)

    def run(self, query_name, sql):
        hints = self.providers.hints_provider.run_query(query_name, sql)
        if not hints:
            return
        normal_res = self.providers.exec_provider.get_multiple_results(
            query_name, sql, hints=[]
        )
        hinted_res = self.providers.exec_provider.get_multiple_results(
            query_name, sql, hints=hints
        )
        if len(normal_res) > 0 and len(hinted_res) > 0:
            self.all_stats_by_query[query_name] = (normal_res, hinted_res)
            self.median_stats_by_query[query_name] = (
                normal_res[len(normal_res) // 2],
                hinted_res[len(hinted_res) // 2],
            )
            logger.info(
                "query speedup: %.2f",
                normal_res[0].total_duration_us / hinted_res[0].total_duration_us,
            )
            plot_speedup(
                {query_name: self.median_stats_by_query[query_name]},
                self.working_dir / f"{query_name}_speedup.png",
            )

    def finish(self):
        plot_speedup(self.median_stats_by_query, self.working_dir / "speedup.png")
        plot_speedup_with_actual_times(
            self.median_stats_by_query,
            self.working_dir / "speedup_with_actual_times.png",
            bottom_top=10,
            upper_top=0,
        )
        plot_speedup_worst_times(
            self.median_stats_by_query,
            self.working_dir / "speedup_worst_times.png",
            top=10,
        )
        plot_speedup_variance(
            self.all_stats_by_query, self.working_dir / "speedup_variance.png"
        )
        logger.info(
            "plotted speedup at %s with %d queries",
            self.working_dir / "speedup.png",
            len(self.median_stats_by_query),
        )

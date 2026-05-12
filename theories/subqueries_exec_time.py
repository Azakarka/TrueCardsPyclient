from .itherory import ITheory

from plot import plot_subquery_times

from hints import CardHint


class SubqueriesExecutionTime(ITheory):
    hints_by_query: dict[str, list[CardHint]] = {}

    @classmethod
    def get_name(cls):
        return "SubqueriesExecutionTime"

    def __init__(self, providers, working_dir):
        super().__init__(providers=providers, working_dir=working_dir)

    def run(self, query_name, sql):
        hints = self.providers.hints_provider.run_query(query_name, sql)
        if not hints:
            return
        self.hints_by_query[query_name] = hints

    def finish(self):
        plot_subquery_times(
            self.hints_by_query, self.working_dir / "qerror_histogram.png", top=5
        )

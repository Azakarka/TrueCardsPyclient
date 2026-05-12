from .itherory import ITheory

from plot import plot_qerror_by_size, plot_qerror_histogram, plot_query_qerror

from pathlib import Path


from hints import filter_ok_hints, enrich_with_true_cards


class QError(ITheory):
    hints_by_query = {}

    @classmethod
    def get_name(cls):
        return "QError"

    def __init__(self, providers, working_dir):
        super().__init__(providers=providers, working_dir=working_dir)

    def run(self, query_name: str, sql: Path):
        true_cards = self.providers.hints_provider.run_query(query_name, sql)
        if not true_cards:
            return
        hints = self.providers.explain_provider.run_query(
            query_name, sql.read_text(), hints=[]
        )
        if not hints:
            return

        self.hints_by_query[query_name] = filter_ok_hints(
            enrich_with_true_cards(hints, true_cards)
        )

        plot_query_qerror(
            query_name,
            self.hints_by_query[query_name],
            out_path=self.working_dir / f"qerror_{query_name}.png",
        )

    def finish(self):
        plot_qerror_histogram(
            self.hints_by_query, self.working_dir / "qerror_histogram.png"
        )
        plot_qerror_by_size(
            self.hints_by_query, self.working_dir / "qerror_by_size.png"
        )

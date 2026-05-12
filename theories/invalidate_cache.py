from .itherory import ITheory


import logging

logger = logging.getLogger(__name__)


class InvalidateCache(ITheory):
    settings: dict

    @classmethod
    def get_name(cls):
        return "InvalidateCache"

    def __init__(self, providers, working_dir, settings: dict):
        super().__init__(providers=providers, working_dir=working_dir)
        self.settings = settings
        logger.info("create %s with settings %s", self.get_name(), self.settings)

    def run(self, query_name, sql):
        if "invalidate_broken_ecost" in self.settings:
            ecost_hints = self.providers.explain_provider.run_query(
                query_name, sql.read_text(), hints=[]
            )
            if ecost_hints is None:
                return
            self.providers.hints_provider.invalidate_broken_ecost(
                query_name, ecost_hints
            )

        if "invalidate_one_table" in self.settings:
            self.providers.hints_provider.invalidate_cached_one_table_hints(query_name)

    def finish(self):
        if "invalidate_exec" in self.settings:
            targets = self.settings.get("invalidate_exec", [])
            for target in targets:
                self.providers.exec_provider.invalidate_cache(target)

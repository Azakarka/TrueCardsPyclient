from providers import ProviderFactory

from pathlib import Path


class ITheory:
    providers: ProviderFactory
    working_dir: Path

    @classmethod
    def get_name(cls):
        raise NotImplementedError()

    def __init__(self, providers, working_dir):
        self.providers = providers
        self.working_dir = working_dir
        self.working_dir.mkdir(exist_ok=True)

    def run(self, query_name: str, sql: Path):
        raise NotImplementedError()

    def finish(self):
        raise NotImplementedError()

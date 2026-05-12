from .exec_provider import ExecProvider
from .hints_provider import HintsProvider

from .explain_provider import ExplainProvider

from pathlib import Path


class ProviderFactory:
    hints_provider: HintsProvider
    exec_provider: ExecProvider
    explain_provider: ExplainProvider

    def __init__(self, client, working_dir: Path, quick_mode: bool):
        working_dir.mkdir(exist_ok=True)
        self.hints_provider = HintsProvider(
            client, working_dir=working_dir / "hints_provider", quick_mode=quick_mode
        )
        self.exec_provider = ExecProvider(
            client,
            working_dir=working_dir / "exec_provider",
            quick_mode=quick_mode,
        )
        self.explain_provider = ExplainProvider(
            client, working_dir=working_dir / "explain_provider", quick_mode=quick_mode
        )

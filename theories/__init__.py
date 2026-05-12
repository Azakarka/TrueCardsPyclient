from .normal_exec_speedup import NormalExecSpeedup
from .qerror import QError
from .itherory import ITheory
from .early_injection import EarlyInjection
from .subqueries_exec_time import SubqueriesExecutionTime
from .invalidate_cache import InvalidateCache
from .plans import PlansTheory
from .coverage import Coverage

from providers import ProviderFactory

from pathlib import Path

import logging
import time

logger = logging.getLogger(__name__)


class TheoriesRunner:
    providers: ProviderFactory
    working_dir: Path
    theories: list[ITheory]

    def __init__(self, providers, working_dir, settings: dict):
        self.providers = providers
        self.working_dir = working_dir
        self.working_dir.mkdir(exist_ok=True)
        settings = settings.get("Theories", {})
        self.theories = [
            PlansTheory(
                self.providers,
                working_dir=self.working_dir / "plans",
                settings=settings.get(PlansTheory.get_name(), {}),
            ),
            NormalExecSpeedup(
                self.providers,
                working_dir=self.working_dir / "normal_exec_speedup",
            ),
            QError(self.providers, working_dir=self.working_dir / "qerror"),
            EarlyInjection(
                self.providers, working_dir=self.working_dir / "early_injection"
            ),
            SubqueriesExecutionTime(
                self.providers, working_dir=self.working_dir / "subqueries_exec_time"
            ),
            InvalidateCache(
                self.providers,
                working_dir=self.working_dir / "invalidate_ecost",
                settings=settings.get(InvalidateCache.get_name(), {}),
            ),
            Coverage(
                self.providers,
                working_dir=self.working_dir / "coverage",
            ),
        ]
        self.theories = self._filter_theories(settings)
        logger.info("theories: %s", [theory.get_name() for theory in self.theories])

    def run(self, query_name, sql: Path):
        logger.info("running theories on %s", query_name)
        for theory in self.theories:
            t0 = time.time()
            logger.info("running theory %s", theory.get_name())
            theory.run(query_name, sql)
            logger.info(
                "theory %s finished in %.2f seconds",
                theory.get_name(),
                time.time() - t0,
            )

    def finish(self):
        for theory in self.theories:
            logger.info(f"{theory.get_name()} started finishing")
            theory.finish()
            logger.info(f"{theory.get_name()} finished")

    def _filter_theories(self, settings: dict):
        theories_set = settings.keys()
        return [theory for theory in self.theories if theory.get_name() in theories_set]

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import List, Optional

from client import ExecResult, YdbClient
from hints import CardHint

logger = logging.getLogger(__name__)


@dataclass
class QueryStats:
    TotalTimeMs: int
    CpuTimeMs: int

    @property
    def cpu_usage(self) -> float:
        return self.CpuTimeMs / self.TotalTimeMs


@dataclass
class StatsContext:
    query: str = ""
    normal: QueryStats | None = None
    hinted: QueryStats | None = None
    hinted_bytes: QueryStats | None = None


@dataclass
class ExecResults:
    normal: ExecResult | None = None
    hinted: ExecResult | None = None
    hinted_bytes: ExecResult | None = None


def extract_stats(res: ExecResult) -> QueryStats:
    stats = QueryStats(
        TotalTimeMs=int(res.total_duration_us / 1000),
        CpuTimeMs=int(res.total_cpu_time_us / 1000),
    )
    return stats

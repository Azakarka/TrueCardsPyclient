"""Extract TrueCardinalityHints from a YDB EXPLAIN plan and build hint pragmas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class CardHint:
    """One TrueCardinalityHints entry from SimplifiedPlan.OptimizerStats."""

    labels: List[str]
    e_rows: float
    t_rows: float
    e_cost: float
    t_cost: float
    cpu_time_us: int
    total_time_us: int

    @property
    def size(self) -> int:
        return len(self.labels)

    @property
    def q_error(self) -> float:
        assert self.e_rows != 0 and self.t_rows != 0
        e = max(self.e_rows, 1.0)
        t = max(self.t_rows, 1.0)
        return max(e / t, t / e)


def filter_ok_hints(hints: List[CardHint]) -> List[CardHint]:
    return [h for h in hints if h.t_rows > 0]


def extract_hints(plan: dict) -> list[CardHint]:
    simplified = plan.get("SimplifiedPlan") or {}
    stats = simplified.get("OptimizerStats") or {}
    raw_hints = stats.get("TrueCardinalityHints") or []
    return [_parse_hint(h) for h in raw_hints]


def build_hints_pragma(hints: list[CardHint]) -> str:
    """Build a PRAGMA ydb.OptimizerHints string with Rows(# true_count) for each hint."""
    if len(hints) == 0:
        return 'PRAGMA kikimr.CostBasedOptimizationLevel = "3";\n'
    lines = []
    for h in hints:
        if h.t_rows > 0:
            labels = " ".join(h.labels)
            lines.append(f"    Rows({labels} # {h.t_rows:.0f})")
    body = "\n".join(lines)
    return (
        'PRAGMA kikimr.CostBasedOptimizationLevel = "3";\n'
        f"PRAGMA ydb.OptimizerHints =\n'\n{body}\n';\n"
    )


def build_bytes_hints_pragma(hints: List[CardHint]) -> str:
    """Build a PRAGMA ydb.OptimizerHints string with Rows(# true_count) for each hint."""
    if not hints:
        return 'PRAGMA kikimr.CostBasedOptimizationLevel = "3";\n'
    lines = []
    for h in hints:
        if h.t_cost > 0:
            labels = " ".join(h.labels)
            lines.append(f"    Bytes({labels} # {h.t_cost:.0f})")
    body = "\n".join(lines)
    return (
        'PRAGMA kikimr.CostBasedOptimizationLevel = "3";\n'
        f"PRAGMA ydb.OptimizerHints =\n'\n{body}\n';\n"
    )


def enrich_with_true_cards(
    hints: List[CardHint], true_cards: List[CardHint]
) -> List[CardHint]:
    res = []
    true_cards_set = {}
    for h in true_cards:
        assert h.t_rows > 0, h
        true_cards_set[tuple(h.labels)] = h

    for h in hints:
        true_card = true_cards_set.get(tuple(h.labels))
        if true_card:
            assert h.t_rows == 0 or true_card.t_rows == h.t_rows
            res.append(
                CardHint(
                    labels=h.labels,
                    e_rows=h.e_rows,
                    t_rows=true_card.t_rows,
                    e_cost=h.e_cost,
                    t_cost=true_card.t_cost,
                    cpu_time_us=true_card.cpu_time_us,
                    total_time_us=true_card.total_time_us,
                )
            )
            continue
        res.append(h)
    return res


def _parse_hint(h: dict) -> CardHint:
    labels = [s for s in str(h.get("Labels", "")).split(",") if s]
    return CardHint(
        labels=sorted(labels),
        e_rows=float(h.get("E-Rows", 0)),
        t_rows=float(h.get("T-Rows", 0)),
        e_cost=float(h.get("E-Cost", 0)),
        t_cost=float(h.get("T-Cost", 0)),
        cpu_time_us=int(h.get("Stats", {}).get("CpuTimeUs", 0)),
        total_time_us=int(h.get("Stats", {}).get("TotalTimeUs", 0)),
    )

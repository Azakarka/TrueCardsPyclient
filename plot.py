"""Visualisations over CardHints and exec timing data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd


from client import ExecResult
from hints import CardHint

logger = logging.getLogger(__name__)

from stats import StatsContext


def _clip(x: float) -> float:
    return max(float(x), 1.0)


def plot_failed_collected_hints(
    hints_by_query: Dict[str, List[CardHint]], out_path: Path
):
    records = []
    for query_name, hints in hints_by_query.items():
        total = len(hints)
        t_cost_zero = sum(1 for h in hints if h.t_cost == 0)
        e_cost_neg = sum(1 for h in hints if h.e_cost < 0)

        if e_cost_neg == 0 and t_cost_zero == 0:
            continue
        records.append(
            {
                "query": query_name,
                "metric": "t_cost == 0",
                "count": t_cost_zero,
                "fraction": t_cost_zero / total if total > 0 else 0,
            }
        )
        records.append(
            {
                "query": query_name,
                "metric": "e_cost < 0",
                "count": e_cost_neg,
                "fraction": e_cost_neg / total if total > 0 else 0,
            }
        )
        records.append(
            {
                "query": query_name,
                "metric": "total",
                "count": total,
                "fraction": 1,
            }
        )
    if len(records) == 0:
        logger.info("no failed collected hints")
        return

    df = pd.DataFrame(records)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(records) * 1.2), 6))

    sns.barplot(
        data=df,
        x="query",
        y="count",
        hue="metric",
        palette=["#4C72B0", "#DD8452", "#55A868"],
        ax=ax,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%d", fontsize=8, padding=2)

    ax.set_xlabel("Query", fontsize=12)
    ax.set_ylabel("Number of hints", fontsize=12)
    ax.set_title("Hint anomalies per query: t_cost == 0  vs  e_cost < 0", fontsize=14)
    ax.legend(title="Condition")

    if len(records) > 8:
        ax.tick_params(axis="x", rotation=45)
        fig.subplots_adjust(bottom=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved → %s", out_path)


def plot_estimate_vs_true(
    hints_by_query: Dict[str, List[CardHint]], out_path: Path
) -> None:
    """Log-log scatter: one dot per hint, coloured by query."""
    fig, ax = plt.subplots(figsize=(8, 8))
    for query, hints in hints_by_query.items():
        xs = [_clip(h.e_rows) for h in hints]
        ys = [_clip(h.t_rows) for h in hints]
        ax.scatter(xs, ys, alpha=0.7, label=query, s=30)
    lo, hi = _square_limits(ax)
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="perfect")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Estimated rows")
    ax.set_ylabel("True rows")
    ax.set_title("Estimator accuracy per subplan")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    if len(hints_by_query) <= 20:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_qerror_histogram(
    hints_by_query: Dict[str, list[CardHint]], out_path: Path
) -> None:
    """Histogram of q-error across all queries."""
    all_q = [h.q_error for hs in hints_by_query.values() for h in hs]
    if not all_q:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.logspace(0, np.log10(max(all_q) + 1), 40)
    ax.hist(all_q, bins=bins, color="steelblue", edgecolor="white")
    ax.set_xscale("log")
    ax.set_xlabel("Q-error = max(E/T, T/E)")
    ax.set_ylabel("Subplans")
    ax.set_title(f"Q-error distribution ({len(all_q)} subplans)")
    ax.axvline(1.0, color="k", linestyle="--", linewidth=1)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_qerror_by_size(
    hints_by_query: Dict[str, list[CardHint]], out_path: Path
) -> None:
    """Q-error boxplot grouped by join size (number of tables)."""
    data = {}
    for hints in hints_by_query.values():
        for h in hints:
            data.setdefault("q-error", []).append(h.q_error)
            data.setdefault("size", []).append(h.size)

    if len(data) == 0:
        return

    df = pd.DataFrame(data)

    df = df.sort_values(by=["size"])

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        df,
        x="size",
        y="q-error",
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Subplan size (tables joined)")
    ax.set_ylabel("Q-error")
    ax.set_title(f"Estimation error vs join size")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_qerror_by_size_with_expansion(
    hints_by_query_and_size: Dict[str, Dict[int, list[CardHint]]],
    out_path: Path,
) -> None:
    data = {}
    for _, hints_with_sizes in hints_by_query_and_size.items():
        for max_size, hints in hints_with_sizes.items():
            for h in hints:
                data.setdefault("q-error", []).append(h.q_error)
                data.setdefault("max_size", []).append(max_size)
                data.setdefault("size", []).append(h.size)
    if len(data) == 0:
        return

    df = pd.DataFrame(data)

    df = df.sort_values(by=["size", "max_size"])

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        df,
        x="size",
        y="q-error",
        hue="max_size",
        palette="Set2",
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Subplan size (tables joined)")
    ax.set_ylabel("Q-error")
    ax.set_title(f"Estimation error vs join size with max_size param")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def do_relative_increase(
    stats: Dict[str, float],
    out_path: Path,
    ylabel: str,
    title: str,
    top: int | None = 5,
):
    items = sorted(
        stats.items(),
        key=lambda kv: kv[1],
        reverse=True,
    )
    if not items:
        return
    avg = sum(stats.values()) / len(stats.values())
    if top is not None and 2 * top < len(items):
        middle = items[top:-top]
        middle_median = middle[len(middle) // 2][1]
        items = items[:top] + [("...", middle_median)] + items[-top:]
    rel_incs = [avg] + [kv[1] for kv in items]
    names = ["avg"] + [kv[0] for kv in items]
    colors = ["seagreen" if s >= 1 else "tomato" for s in rel_incs]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.6), 5))
    bars = ax.bar(names, rel_incs, color=colors, edgecolor="white")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1, label="no change")
    for bar, s in zip(bars, rel_incs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{s:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_speedup(
    exec_by_query: Dict[str, tuple[ExecResult, ExecResult]], out_path: Path
):
    stats = {}
    for query_name, (normal, hinted) in exec_by_query.items():
        stats[query_name] = normal.total_duration_us / hinted.total_duration_us
    top = 5
    do_relative_increase(
        stats,
        out_path,
        ylabel="Speedup (normal / hinted)",
        title=f"Query speedup with true-cardinality hints (top {top} best and worst)",
        top=top,
    )


def plot_speedup_variance(
    exec_by_query: Dict[str, tuple[list[ExecResult], list[ExecResult]]], out_path: Path
) -> None:
    records = []
    total_sum = 0.0
    total_count = 0

    for query_name, (normal, hinted) in exec_by_query.items():
        for n, h in zip(normal, hinted):
            sp = n.total_duration_us / h.total_duration_us
            records.append({"query": query_name, "speedup": sp})
            total_sum += sp
            total_count += 1

    if total_count == 0:
        return

    avg = total_sum / total_count
    df = pd.DataFrame(records)

    top = 5
    medians = df.groupby("query")["speedup"].median().sort_values(ascending=False)

    if len(medians) > 2 * top:
        keep = list(medians.head(top).index) + list(medians.tail(top).index)
    else:
        keep = list(medians.index)

    df = df[df["query"].isin(keep)]
    order = [q for q in medians.index if q in keep]

    fig, ax = plt.subplots(figsize=(max(8, len(order) * 0.8), 5))

    # sns.boxplot(
    # data=df,
    # x="query",
    # y="speedup",
    # order=order,
    # ax=ax,
    # boxprops=dict(facecolor="lightblue", alpha=0.6),
    # fliersize=0,
    # )
    sns.stripplot(
        data=df,
        x="query",
        y="speedup",
        order=order,
        ax=ax,
        color="orange",
        edgecolor="black",
        linewidth=0.5,
        size=5,
        jitter=True,
        alpha=0.7,
    )

    medians = df.groupby("query")["speedup"].median()
    for i, q in enumerate(order):
        ax.scatter(
            i,
            medians[q],
            color="red",
            edgecolor="black",
            s=40,
            zorder=10,
            marker="D",
            linewidth=1,
            label="median" if i == 0 else None,
        )

    ax.axhline(1.0, color="k", linestyle="--", linewidth=1, label="no change")

    ax.set_ylabel("Speedup (normal / hinted)")
    ax.set_title(
        f"Query speedup with true-cardinality hints (top {top} best and worst)"
    )
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_speedup_worst_times(
    exec_by_query: Dict[str, tuple[ExecResult, ExecResult]], out_path: Path, top=10
):
    record = []
    for k, v in exec_by_query.items():
        record.append(
            {
                "query_name": k,
                "normal_time": v[0].total_duration_us / 1000 / 1000,
                "hinted_time": v[1].total_duration_us / 1000 / 1000,
            }
        )
    if len(record) == 0:
        return

    df = pd.DataFrame(record)

    df["worst_time"] = df[["normal_time", "hinted_time"]].max(axis=1)
    df = df.sort_values("worst_time", ascending=False)
    df = df.head(top)

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.6), 5))

    df = df.melt(
        id_vars="query_name",
        value_vars=["normal_time", "hinted_time"],
        var_name="type",
        value_name="time",
    )

    sns.barplot(
        df,
        x="query_name",
        y="time",
        hue="type",
        palette={"normal_time": "#e74c3c", "hinted_time": "#2ecc71"},
        alpha=0.8,
        ax=ax,
    )
    ax.set_ylabel("Normal and hinted times seconds")
    ax.set_xlabel("Query name")
    ax.set_title("Worst exec times")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_speedup_with_actual_times(
    exec_by_query: Dict[str, tuple[ExecResult, ExecResult]],
    out_path: Path,
    bottom_top: int = 5,
    upper_top: int = 5,
):
    record = []
    for k, v in exec_by_query.items():
        record.append(
            {
                "query_name": k,
                "normal_time": v[0].total_duration_us / 1000 / 1000,
                "hinted_time": v[1].total_duration_us / 1000 / 1000,
            }
        )
    if len(record) == 0:
        return

    df = pd.DataFrame(record)

    df["speedup"] = df["normal_time"] / df["hinted_time"]
    df = df.sort_values("speedup", ascending=True)
    df = pd.concat([df.head(bottom_top), df.tail(upper_top)])

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.6), 5))

    df = df.melt(
        id_vars="query_name",
        value_vars=["normal_time", "hinted_time"],
        var_name="type",
        value_name="time",
    )

    sns.barplot(
        df,
        x="query_name",
        y="time",
        hue="type",
        palette={"normal_time": "#e74c3c", "hinted_time": "#2ecc71"},
        alpha=0.8,
        ax=ax,
    )
    ax.set_ylabel("Normal and hinted times seconds")
    ax.set_xlabel("Query name")
    ax.set_title("Speedup with actual times")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_barplot_by_query(
    exec_by_query: Dict[str, float],
    out_path: Path,
    title,
    xlabels,
    ylabels,
    is_sort_ascending: bool,
    top: int | None,
):
    record = [{"query_name": k, "value": v} for k, v in exec_by_query.items()]
    if len(record) == 0:
        return
    df = pd.DataFrame(record)
    df = df.sort_values("value", ascending=is_sort_ascending)
    if top is not None:
        df = df.head(top)
    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.6), 5))
    sns.barplot(df, x="query_name", y="value", ax=ax)
    plt.title(title)
    plt.xlabel(xlabels)
    plt.ylabel(ylabels)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_total_times(exec_by_query: Dict[str, StatsContext], out_path: Path):
    records = []
    for query_name, stats in exec_by_query.items():
        denom = 1000
        records.append(
            {
                "query": query_name,
                "metric": "normal time",
                "count": stats.normal.TotalTimeMs // denom,
            }
        )
        records.append(
            {
                "query": query_name,
                "metric": "hinted time",
                "count": stats.hinted.TotalTimeMs // denom,
            }
        )
        records.append(
            {
                "query": query_name,
                "metric": "hinted bytes time",
                "count": (
                    stats.hinted_bytes.TotalTimeMs // denom
                    if stats.hinted_bytes is not None
                    else 0
                ),
            }
        )

    df = pd.DataFrame(records)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(max(8, len(exec_by_query) * 1.2), 6))

    sns.barplot(
        data=df,
        x="query",
        y="count",
        hue="metric",
        palette=["#4C72B0", "#DD8452", "#55A868"],
        ax=ax,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%d", fontsize=8, padding=2)

    ax.set_xlabel("Query", fontsize=12)
    ax.set_ylabel("Time (seconds)", fontsize=12)
    ax.set_title("Query execution times", fontsize=14)
    ax.legend(title="Modes")

    if len(exec_by_query) > 8:
        ax.tick_params(axis="x", rotation=45)
        fig.subplots_adjust(bottom=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved → %s", out_path)


def plot_stages_status(
    exec_by_query: Dict[str, StatsContext],
    hints_by_query: Dict[str, List[CardHint]],
    out_path: Path,
):
    stages = [
        "hint total",
        "hint !0",
        "exec normal",
        "exec hinted",
        "exec hinted (bytes)",
    ]

    all_queries = sorted(
        list(set(exec_by_query.keys()).union(set(hints_by_query.keys())))
    )
    cell_text = []
    cell_colors = []
    for query_name in all_queries:
        row_text = []
        row_colors = []

        if not query_name in hints_by_query:
            row_text.append("—")
            row_colors.append("#f0f0f0")
            row_text.append("—")
            row_colors.append("#f0f0f0")
        else:
            row_text.append(len(hints_by_query[query_name]))
            row_colors.append("#d4edda")
            row_text.append(
                len([h for h in hints_by_query[query_name] if h.t_rows != 0])
            )
            row_colors.append("#d4edda")

        if not query_name in exec_by_query:
            for _ in range(3):
                row_text.append("—")
                row_colors.append("#f0f0f0")
        else:
            exec = exec_by_query[query_name]

            def exec_status(stats):
                if stats is None:
                    row_text.append("✗")
                    row_colors.append("#f8d7da")
                else:
                    row_text.append(str(stats.TotalTimeMs // 1000) + "s")
                    row_colors.append("#d4edda")

            exec_status(exec.normal)
            exec_status(exec.hinted)
            exec_status(exec.hinted_bytes)

        cell_text.append(row_text)
        cell_colors.append(row_colors)

    fig, ax = plt.subplots(
        figsize=(max(10, len(stages) * 1.3), max(3, len(all_queries) * 0.5))
    )
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        cellColours=cell_colors,
        rowLabels=all_queries,
        colLabels=stages,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    ax.set_title("Pipeline stages status per query", fontsize=14, pad=20)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("saved → %s", out_path)


def plot_query_qerror(query_name: str, hints: list[CardHint], out_path: Path) -> None:
    """Bar chart of q-error per hint, grouped/sorted by join size."""
    hints = hints
    if not hints:
        return
    sorted_hints = sorted(hints, key=lambda h: (h.size, h.q_error))
    labels = [
        ",".join(h.labels) if len(h.labels) <= 3 else f"{len(h.labels)} tables"
        for h in sorted_hints
    ]
    qerrors = [h.q_error for h in sorted_hints]
    colors = ["seagreen" if q < 2 else "gold" if q < 10 else "tomato" for q in qerrors]

    fig, ax = plt.subplots(figsize=(max(8, len(hints) * 0.4), 5))
    ax.bar(range(len(qerrors)), qerrors, color=colors, edgecolor="white")
    ax.set_yscale("log")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("Q-error (log scale)")
    ax.set_title(f"Q-error per subplan — {query_name}")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    # size boundaries
    prev_size = None
    for i, h in enumerate(sorted_hints):
        if h.size != prev_size:
            if prev_size is not None:
                ax.axvline(i - 0.5, color="gray", linewidth=0.8, linestyle=":")
            prev_size = h.size
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_subquery_times(
    hints_by_query: dict[str, list[CardHint]], out_path: Path, top=5
):
    data = {}
    for query, hints in hints_by_query.items():
        for hint in hints:
            data.setdefault("query", []).append(query)
            data.setdefault("total_time_us", []).append(hint.total_time_us)
            data.setdefault("size", []).append(hint.size)
    if len(data) == 0:
        return
    df = pd.DataFrame(data=data)

    df = df.sort_values(["size", "total_time_us"], ascending=False)
    df = df.groupby("size").head(top)

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.barplot(df, x="query", y="total_time_us", ax=ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _square_limits(ax):
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    lo = min(xlim[0], ylim[0], 1.0)
    hi = max(xlim[1], ylim[1], 10.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    return lo, hi

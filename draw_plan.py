"""Render a YDB query plan (Plan or SimplifiedPlan) as a tree.

Works on the JSON shape produced by KQP's EXPLAIN — both the full ``Plan``
and the ``SimplifiedPlan`` use the same node fields (``Node Type``,
``PlanNodeId``, ``Plans`` for children, ``Operators`` for per-stage info),
so a single walker handles either.

Usage (function):
    from draw_plan import draw_plan
    draw_plan(plan_dict, out="my_plan", fmt="svg")

Usage (CLI):
    python draw_plan.py path/to/plan.json
    python draw_plan.py path/to/0.exec.res.json --variant normal --kind SimplifiedPlan
    python draw_plan.py path/to/0.plan.json -o out/0 --fmt svg,png
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from html import escape
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

import graphviz


# ── colour scheme by node type ───────────────────────────────────────────────

_COLOR_RULES = [
    ("TableFullScan", "#c8e6c9"),
    ("TablePointLookup", "#a5d6a7"),
    ("TableRangeScan", "#a5d6a7"),
    ("Lookup", "#a5d6a7"),
    ("InnerJoin", "#fff59d"),
    ("LeftJoin", "#fff59d"),
    ("RightJoin", "#fff59d"),
    ("CrossJoin", "#ffe082"),
    ("Join", "#fff59d"),
    ("Aggregate", "#bbdefb"),
    ("Filter", "#ffcdd2"),
    ("HashShuffle", "#e1bee7"),
    ("Broadcast", "#e1bee7"),
    ("Map", "#d1c4e9"),
    ("UnionAll", "#d1c4e9"),
    ("Merge", "#d1c4e9"),
    ("Sort", "#ffe0b2"),
    ("Limit", "#ffe0b2"),
    ("TopSort", "#ffe0b2"),
    ("ResultSet", "#cfd8dc"),
    ("Query", "#eceff1"),
    ("Stage", "#f5f5f5"),
]


def _color_for(node_type: str) -> str:
    for needle, color in _COLOR_RULES:
        if needle in node_type:
            return color
    return "#ffffff"


# ── helpers ──────────────────────────────────────────────────────────────────

def _to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _fmt_num(x: Any) -> str:
    f = _to_float(x)
    if f is None:
        return str(x)
    if f >= 1e12:
        return f"{f:.2e}"
    if f >= 1e9:
        return f"{f/1e9:.2f}B"
    if f >= 1e6:
        return f"{f/1e6:.2f}M"
    if f >= 1e3:
        return f"{f/1e3:.2f}K"
    if f == int(f):
        return str(int(f))
    return f"{f:.2f}"


def _fmt_dur_us(us: Any) -> str:
    """Format a duration given in microseconds."""
    f = _to_float(us)
    if f is None:
        return ""
    if f < 1000:
        return f"{int(f)}µs"
    if f < 1_000_000:
        return f"{f/1000:.1f}ms"
    return f"{f/1_000_000:.2f}s"


def _fmt_dur_ms(ms: Any) -> str:
    """Format a duration given in milliseconds."""
    f = _to_float(ms)
    if f is None:
        return ""
    if f < 1:
        return f"{f*1000:.0f}µs"
    if f < 1000:
        return f"{f:.1f}ms"
    return f"{f/1000:.2f}s"


def _fmt_bytes(b: Any) -> str:
    f = _to_float(b)
    if f is None:
        return ""
    for unit, scale in (("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10)):
        if f >= scale:
            return f"{f/scale:.1f}{unit}"
    return f"{int(f)}B"


# ── stage-stats merge ────────────────────────────────────────────────────────
#
# SimplifiedPlan operators have A-SelfCpu/A-Cpu (in ms) but no wall-clock
# duration. Wall time is carried by the FULL Plan's per-stage Stats dict
# (StageDurationUs = the longest actor instance, i.e. real wall for the stage;
# DurationUs.Sum = sum across instances). We map full-Plan operators back to
# SimplifiedPlan operators by (Name, Table or Condition or Predicate) — that
# tuple is unique enough for the queries we render.

def _op_key(op: Dict[str, Any]) -> tuple:
    name = op.get("Name", "")
    disc = op.get("Table") or op.get("Condition") or op.get("Predicate") or ""
    return (name, str(disc))


def _collect_stage_stats(full_plan: Optional[Dict[str, Any]]) -> Dict[tuple, Dict[str, Any]]:
    """Walk the full Plan and index per-stage timings by operator key.

    Each entry also carries a ``stage_id`` shared by every operator fused into
    the same KQP stage — used to draw cluster boxes around co-located ops.
    """
    out: Dict[tuple, Dict[str, Any]] = {}
    if not full_plan:
        return out

    counter = [0]

    def visit(n: Dict[str, Any]) -> None:
        s = n.get("Stats") or {}
        if isinstance(s, dict):
            stage_dur_us = s.get("StageDurationUs")
            cpu = s.get("CpuTimeUs")
            cpu_sum_us = cpu.get("Sum") if isinstance(cpu, dict) else cpu
            dur = s.get("DurationUs")
            dur_sum_us = dur.get("Sum") if isinstance(dur, dict) else dur
            mm = s.get("MaxMemoryUsage") or {}
            host_peak = max(
                (c.get("PeakMemoryUsageBytes", 0) or 0
                 for c in s.get("ComputeNodes", []) or []),
                default=0,
            )
            if stage_dur_us is not None or cpu_sum_us is not None:
                counter[0] += 1
                sid = f"s{counter[0]}"
                for op in n.get("Operators", []) or []:
                    out.setdefault(_op_key(op), {
                        "stage_id": sid,
                        "stage_wall_us": stage_dur_us,
                        "stage_cpu_us": cpu_sum_us,
                        "stage_dur_sum_us": dur_sum_us,
                        "tasks": s.get("Tasks"),
                        "mem_grant_max": mm.get("Max"),
                        "mem_grant_sum": mm.get("Sum"),
                        "mem_real_host_peak": host_peak or None,
                    })
        for c in n.get("Plans", []) or []:
            visit(c)

    visit(full_plan)
    return out


def _ratio_label(e: Any, a: Any) -> str:
    ef, af = _to_float(e), _to_float(a)
    if ef is None or af is None or ef <= 0:
        return ""
    r = af / ef
    if r >= 1:
        return f"×{r:.1f}"
    return f"÷{1/r:.1f}"


def _is_misestimate(e: Any, a: Any, factor: float = 4.0) -> bool:
    ef, af = _to_float(e), _to_float(a)
    if ef is None or af is None or ef <= 0 or af <= 0:
        return False
    return max(af / ef, ef / af) >= factor


# ── node label rendering ─────────────────────────────────────────────────────

def _operator_lines(
    op: Dict[str, Any],
    stage_stats: Optional[Dict[tuple, Dict[str, Any]]] = None,
) -> List[str]:
    """Compact one-operator summary (used inside the HTML label)."""
    rows: List[str] = []
    name = op.get("Name", "")
    table = op.get("Table") or ""
    head = name + (f" · {table}" if table else "")
    rows.append(f"<b>{escape(head)}</b>")

    e_rows, a_rows = op.get("E-Rows"), op.get("A-Rows")
    e_size, a_size = op.get("E-Size"), op.get("A-Size")

    # rows + size collapsed into one line each, with A first when present
    if e_rows is not None or a_rows is not None:
        bits = []
        if a_rows is not None:
            bits.append(f"<b>A={_fmt_num(a_rows)}</b>")
        if e_rows is not None:
            bits.append(f"E={_fmt_num(e_rows)}")
        if e_rows is not None and a_rows is not None:
            r = _ratio_label(e_rows, a_rows)
            if r:
                color = "red" if _is_misestimate(e_rows, a_rows) else "gray"
                bits.append(f'<font color="{color}">{r}</font>')
        rows.append("rows " + " ".join(bits))

    if e_size is not None or a_size is not None:
        bits = []
        if a_size is not None:
            bits.append(f"<b>A={_fmt_num(a_size)}</b>")
        if e_size is not None:
            bits.append(f"E={_fmt_num(e_size)}")
        rows.append("size " + " ".join(bits))

    # CPU: per-operator from SimplifiedPlan (already in ms)
    a_self_cpu = op.get("A-SelfCpu")
    a_cum_cpu = op.get("A-Cpu")
    if a_self_cpu is not None or a_cum_cpu is not None:
        bits = []
        if a_self_cpu is not None:
            bits.append(f"<b>self {_fmt_dur_ms(a_self_cpu)}</b>")
        if a_cum_cpu is not None and a_self_cpu != a_cum_cpu:
            bits.append(f'<font color="#777777">Σ {_fmt_dur_ms(a_cum_cpu)}</font>')
        rows.append("cpu " + " ".join(bits))

    # Wall: stage-level from full Plan, attached if we found a match
    stage = (stage_stats or {}).get(_op_key(op))
    if stage:
        wall = stage.get("stage_wall_us")
        if wall is not None:
            rows.append(f'<font color="#444444">wall {_fmt_dur_us(wall)}</font>')
        # Memory: per-stage grant (Sum across tasks) + per-host real peak
        grant_sum = stage.get("mem_grant_sum")
        host_peak = stage.get("mem_real_host_peak")
        if grant_sum or host_peak:
            bits = []
            if grant_sum:
                bits.append(f"<b>Σ {_fmt_bytes(grant_sum)}</b>")
            if host_peak:
                bits.append(f'<font color="#777777">peak/host {_fmt_bytes(host_peak)}</font>')
            rows.append('<font color="#444444">mem </font>' + " ".join(bits))

    e_cost = op.get("E-Cost")
    if e_cost is not None and _to_float(e_cost) not in (None, 0.0):
        rows.append(f"cost {_fmt_num(e_cost)}")

    cond = op.get("Condition") or op.get("Predicate")
    if cond:
        s = str(cond)
        if len(s) > 50:
            s = s[:47] + "..."
        rows.append(f'<font point-size="8" color="#555555">{escape(s)}</font>')

    return rows


def _node_label(
    node: Dict[str, Any],
    stage_stats: Optional[Dict[tuple, Dict[str, Any]]] = None,
) -> str:
    node_type = node.get("Node Type", "?")

    if "HashShuffle" in node_type:
        node_type = "HashShuffle"

    ops = node.get("Operators") or []
    lines: List[str] = []

    # Skip a redundant header when the node has operators — the operator's own
    # bold name (e.g. "InnerJoin (Map) · title") already conveys the type.
    if not ops:
        lines.append(f"<b>{escape(node_type)}</b>")

    for i, op in enumerate(ops):
        if i:
            lines.append('<font color="#cccccc">─</font>')
        lines.extend(_operator_lines(op, stage_stats=stage_stats))

    inner = '<br align="left"/>'.join(lines) + '<br align="left"/>'
    return f'<{inner}>'


def _node_tooltip(node: Dict[str, Any]) -> str:
    """Plain-text tooltip with the full operator JSON (shown on SVG hover)."""
    payload = {k: v for k, v in node.items() if k != "Plans"}
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if len(text) > 4000:
        text = text[:4000] + "\n…"
    return text


def _node_color(node: Dict[str, Any]) -> str:
    node_type = node.get("Node Type", "")
    ops = node.get("Operators") or []
    if ops:
        op_name = ops[0].get("Name", "")
        return _color_for(op_name) or _color_for(node_type)
    return _color_for(node_type)


def _node_border(node: Dict[str, Any]) -> Optional[str]:
    for op in node.get("Operators") or []:
        if _is_misestimate(op.get("E-Rows"), op.get("A-Rows")):
            return "red"
    return None


# ── main rendering ───────────────────────────────────────────────────────────

def build_graph(
    plan: Dict[str, Any],
    *,
    title: str = "",
    rankdir: str = "LR",
    full_plan: Optional[Dict[str, Any]] = None,
) -> graphviz.Digraph:
    """Build a graphviz.Digraph for a Plan or SimplifiedPlan dict.

    Default ``rankdir="LR"`` lays the tree out horizontally with leaf scans
    on the left and the root (Query/ResultSet) on the right — fits a slide
    better than the tall bottom-up layout. Use "BT" for the classic shape.

    If ``full_plan`` is provided (the matching ``Plan`` next to a
    ``SimplifiedPlan``), per-stage wall-clock timings are folded into operator
    labels so bottlenecks are visible at a glance.
    """
    g = graphviz.Digraph("plan", format="svg")
    g.attr(rankdir=rankdir, splines="polyline", nodesep="0.12", ranksep="0.30",
           bgcolor="white")
    if title:
        g.attr(label=title, labelloc="t", fontsize="12")
    g.attr("node", shape="box", style="filled,rounded", fontname="Helvetica",
           fontsize="9", margin="0.06,0.03")
    g.attr("edge", arrowsize="0.6", color="#555555")

    stage_stats = _collect_stage_stats(full_plan)
    counter = [0]

    # Two-pass: first walk the tree to collect (nid, attrs, stage_id) and
    # edges, then emit nodes — putting any stage with ≥2 members inside a
    # dotted cluster subgraph so co-located operators are visually grouped.
    nodes: List[tuple] = []  # (nid, attrs, stage_id_or_None)
    edges: List[tuple] = []  # (child_nid, parent_nid)

    def walk(node: Dict[str, Any]) -> str:
        counter[0] += 1
        nid = f"n{counter[0]}"
        attrs = {
            "label": _node_label(node, stage_stats=stage_stats),
            "fillcolor": _node_color(node),
            "tooltip": _node_tooltip(node),
        }
        border = _node_border(node)
        if border:
            attrs["color"] = border
            attrs["penwidth"] = "2"
        sid = None
        for op in node.get("Operators") or []:
            entry = stage_stats.get(_op_key(op))
            if entry and entry.get("stage_id"):
                sid = entry["stage_id"]
                break
        nodes.append((nid, attrs, sid))
        for child in node.get("Plans", []) or []:
            cid = walk(child)
            # parent is consumer of child output → arrow points up (child→parent)
            edges.append((cid, nid))
        return nid

    walk(plan)

    by_stage: Dict[Optional[str], List[tuple]] = {}
    for nid, attrs, sid in nodes:
        by_stage.setdefault(sid, []).append((nid, attrs))

    for sid, members in by_stage.items():
        if sid is None or len(members) <= 1:
            for nid, attrs in members:
                g.node(nid, **attrs)
        else:
            wall_us = next(
                (info.get("stage_wall_us") for info in stage_stats.values()
                 if info.get("stage_id") == sid),
                None,
            )
            label = f"stage wall {_fmt_dur_us(wall_us)}" if wall_us is not None else "stage"
            with g.subgraph(name=f"cluster_{sid}") as c:
                c.attr(style="dotted", color="#888888", label=label,
                       fontsize="8", labeljust="l", margin="6")
                for nid, attrs in members:
                    c.node(nid, **attrs)

    for cid, nid in edges:
        g.edge(cid, nid)

    return g


def draw_plan(
    plan: Dict[str, Any],
    out_path: Path,
    *,
    fmt: Iterable[str] = ("svg",),
    title: str = "",
    rankdir: str = "LR",
    full_plan: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """Render ``plan`` to one or more files (basename ``out``, no extension).

    Pass ``full_plan`` (the ``Plan`` next to a ``SimplifiedPlan``) to fold
    per-stage wall-clock timings into the labels.

    Returns the list of files written.
    """
    g = build_graph(plan, title=title, rankdir=rankdir, full_plan=full_plan)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for f in fmt:
        # graphviz.render writes <out>.<fmt>
        p = g.render(filename=out_path.name, directory=str(out_path.parent or "."),
                     format=f, cleanup=True)
        written.append(Path(p))
    return written


# ── memory analysis ──────────────────────────────────────────────────────────

def analyze_memory(full_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Walk the full ``Plan`` (NOT SimplifiedPlan — only the full Plan carries
    ``Stats.MaxMemoryUsage`` and ``Stats.ComputeNodes``) and return one row per
    stage, sorted by per-stage memory grant (descending).

    Each row has:
      ``plan_node_id``, ``node_type``, ``tasks``,
      ``grant_max_bytes`` — peak grant of the worst task in the stage,
      ``grant_sum_bytes`` — sum of per-task peaks (the budget the stage commits),
      ``host_peak_bytes`` — max over ``ComputeNodes[].PeakMemoryUsageBytes``
                            (the real high-water mark per physical host).
    """
    rows: List[Dict[str, Any]] = []

    def walk(n: Dict[str, Any]) -> None:
        s = n.get("Stats") or {}
        mm = s.get("MaxMemoryUsage") if isinstance(s, dict) else None
        if isinstance(mm, dict):
            host_peak = max(
                (c.get("PeakMemoryUsageBytes", 0) or 0
                 for c in s.get("ComputeNodes", []) or []),
                default=0,
            )
            rows.append({
                "plan_node_id": n.get("PlanNodeId"),
                "node_type": n.get("Node Type", ""),
                "tasks": s.get("Tasks"),
                "grant_max_bytes": mm.get("Max"),
                "grant_sum_bytes": mm.get("Sum"),
                "host_peak_bytes": host_peak or None,
            })
        for c in n.get("Plans", []) or []:
            walk(c)

    walk(full_plan)
    rows.sort(key=lambda r: r.get("grant_sum_bytes") or 0, reverse=True)
    return rows


def format_memory_table(rows: Iterable[Dict[str, Any]]) -> str:
    """Pretty-print rows from ``analyze_memory`` as a fixed-width table."""
    rows = list(rows)
    if not rows:
        return "(no per-stage memory stats — was this an EXPLAIN ANALYZE result?)"
    header = f'{"#id":>4}  {"T":>3}  {"grant.Max":>10}  {"grant.Sum":>10}  {"realPeak/host":>13}  node'
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f'{(r["plan_node_id"] if r["plan_node_id"] is not None else "?"):>4}  '
            f'{(r["tasks"] if r["tasks"] is not None else "?"):>3}  '
            f'{_fmt_bytes(r["grant_max_bytes"]):>10}  '
            f'{_fmt_bytes(r["grant_sum_bytes"]):>10}  '
            f'{_fmt_bytes(r["host_peak_bytes"]):>13}  '
            f'{r["node_type"][:60]}'
        )
    return "\n".join(lines)


# ── input loading ────────────────────────────────────────────────────────────

def strip_aggregate(plan: Dict[str, Any]) -> Dict[str, Any]:
    while True:
        if plan.get("Node Type", "") in ["Aggregate", "ResultSet", "Query"]:
            plan = plan.get("Plans", [{}])[0]
        else:
            break
    return plan

def extract_plan(
    doc: Dict[str, Any],
    *,
    variant: Optional[str] = None,
    kind: str = "SimplifiedPlan",
) -> Dict[str, Any]:
    """Pull a plan dict out of the various shapes we see on disk.

    Accepts:
      * a plain Plan/SimplifiedPlan dict
      * a ``*.plan.json`` shape: ``{"Plan": {...}, "SimplifiedPlan": {...}}``
      * a ``*.exec.res.json`` shape: ``{"normal": {"plan": {...}}, "hinted": ...}``
    """
    if kind not in ("Plan", "SimplifiedPlan"):
        raise ValueError(f"kind must be 'Plan' or 'SimplifiedPlan', got {kind!r}")

    # variant may name either {variant} or {variant}_res keys (exec.json
    # produced by pyclient uses the _res suffix)
    if variant is not None:
        for k in (variant, f"{variant}_res"):
            if k in doc:
                inner = doc[k]
                if isinstance(inner, dict) and "plan" in inner:
                    inner = inner["plan"]
                if isinstance(inner, dict) and kind in inner:
                    return inner[kind]

    # auto-detect both shapes
    for v in ("normal", "hinted", "hinted_bytes"):
        for k in (v, f"{v}_res"):
            block = doc.get(k)
            if isinstance(block, dict) and "plan" in block:
                return block["plan"][kind]

    # plan.json shape
    if kind in doc:
        return doc[kind]

    # already a node?
    if "Node Type" in doc or "Plans" in doc:
        return doc

    raise KeyError(f"could not find {kind} in document; top-level keys: "
                   f"{sorted(doc.keys())}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def _main() -> None:
    assert __doc__
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", type=Path, help="plan.json or exec.res.json")
    p.add_argument("--kind", choices=("Plan", "SimplifiedPlan"),
                   default="SimplifiedPlan",
                   help="which plan to draw (default: SimplifiedPlan)")
    p.add_argument("--variant", default=None,
                   help="exec.res.json variant: normal / hinted / hinted_bytes "
                        "(default: auto-detect normal)")
    p.add_argument("-o", "--out", default=None,
                   help="output basename without extension "
                        "(default: <input stem>.<kind>)")
    p.add_argument("--fmt", default="svg",
                   help="comma-separated output formats: svg, png, pdf "
                        "(default: svg)")
    p.add_argument("--rankdir", default="LR", choices=("BT", "TB", "LR", "RL"),
                   help="tree direction (default: LR — leaves on the left)")
    p.add_argument("--all-variants", action="store_true",
                   help="if input is exec.res.json, render every variant present")
    p.add_argument("--memory-table", action="store_true",
                   help="also print a per-stage memory table to stdout "
                        "(needs full Plan, i.e. EXPLAIN ANALYZE output)")
    p.add_argument("--no-draw", action="store_true",
                   help="skip rendering the SVG (useful with --memory-table)")
    args = p.parse_args()

    doc = json.loads(args.input.read_text())
    fmts = [s.strip() for s in args.fmt.split(",") if s.strip()]
    stem = args.input.stem  # e.g. "0.exec.res"
    base_out = args.out or str(args.input.with_name(stem))

    variants: List[Optional[str]]
    if args.all_variants:
        variants = [v for v in ("normal", "hinted", "hinted_bytes")
                    if any(isinstance(doc.get(k), dict) for k in (v, f"{v}_res"))]
        if not variants:
            variants = [None]
    else:
        variants = [args.variant]

    for v in variants:
        plan = extract_plan(doc, variant=v, kind=args.kind)
        # Always try to also pull the full Plan — it carries the per-stage
        # Stats (wall, memory) we fold into SimplifiedPlan labels.
        try:
            full = extract_plan(doc, variant=v, kind="Plan")
        except KeyError:
            full = None

        if args.memory_table:
            if full is None:
                print(f"[{v or 'plan'}] no full Plan found in input — can't compute memory table")
            else:
                rows = analyze_memory(full)
                header = f"=== memory by stage [{v or 'plan'}] ==="
                print(header)
                print(format_memory_table(rows))
                print()

        if args.no_draw:
            continue

        suffix = f".{v}" if v else ""
        out = f"{base_out}{suffix}.{args.kind}"
        title = f"{args.input.name}" + (f" [{v}]" if v else "") + f" — {args.kind}"
        written = draw_plan(plan, Path(out), fmt=fmts, title=title, rankdir=args.rankdir,
                            full_plan=full)
        for w in written:
            logger.info("%s", w)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    _main()

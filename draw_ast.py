"""Render the EquiJoin tree from a YQL/KQP textual AST.

Input is the S-expression form printed by KQP (e.g. the body of a
``(let $X (...))`` block ending in ``(return (EquiJoin ...))``). The tool
parses the S-expression, resolves ``$N`` let-bindings, finds the EquiJoin,
walks its join tree, and emits a graphviz tree with:

  * one leaf per EquiJoin input  ─ table path (resolved through KqpTable),
                                    label alias, projected columns, filter
                                    predicate (if wrapped in FlatMap)
  * one internal node per join   ─ join kind (Inner/Left/...) + join_algo
                                    hint, with the equi-keys on incoming
                                    edges

Usage:
    python draw_ast.py path/to/ast.txt           # writes path/to/ast.svg
    python draw_ast.py ast.txt -o out/joins      # writes out/joins.svg
    python draw_ast.py ast.txt --fmt svg,png

Reads stdin if input path is ``-``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from html import escape
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import graphviz

logger = logging.getLogger(__name__)


# ── S-expression parser ──────────────────────────────────────────────────────
#
# YQL textual AST is plain Lisp-style S-expressions with a few quirks:
#   '       — quote prefix on a list/atom (we just drop it; semantically
#             identical for layout purposes — '("a" "b") and ("a" "b") look the
#             same as a 2-element list)
#   "..."   — string atoms with backslash escapes
#   $N      — let-binding reference (parsed as a normal atom)
#
# Sexp = str | List[Sexp]. Strings carry both atoms and quoted strings; we
# strip surrounding quotes during parsing so callers don't have to.

Sexp = Union[str, List["Sexp"]]


class _ParseError(ValueError):
    pass


def parse_sexp(text: str) -> List[Sexp]:
    """Parse a YQL textual AST. Returns the list of top-level forms."""
    i, n = 0, len(text)
    out: List[Sexp] = []

    def skip_ws() -> None:
        nonlocal i
        while i < n:
            c = text[i]
            if c.isspace():
                i += 1
            elif c == "#":  # not standard YQL but harmless
                while i < n and text[i] != "\n":
                    i += 1
            else:
                break

    def read_string() -> str:
        nonlocal i
        assert text[i] == '"'
        i += 1
        buf: List[str] = []
        while i < n:
            c = text[i]
            if c == "\\" and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                i += 1
                return "".join(buf)
            buf.append(c)
            i += 1
        raise _ParseError("unterminated string literal")

    def read_atom() -> str:
        nonlocal i
        start = i
        while i < n and not text[i].isspace() and text[i] not in "()'\"":
            i += 1
        return text[start:i]

    def read_form() -> Sexp:
        nonlocal i
        skip_ws()
        if i >= n:
            raise _ParseError("unexpected EOF")
        c = text[i]
        if c == "'":
            # Quote prefix: ' applies to the next form. We treat quoted lists
            # as ordinary lists (semantically equivalent for our purposes).
            i += 1
            return read_form()
        if c == "(":
            i += 1
            items: List[Sexp] = []
            while True:
                skip_ws()
                if i >= n:
                    raise _ParseError("unclosed list")
                if text[i] == ")":
                    i += 1
                    return items
                items.append(read_form())
        if c == ")":
            raise _ParseError(f"unexpected ')' at {i}")
        if c == '"':
            return read_string()
        return read_atom()

    while True:
        skip_ws()
        if i >= n:
            break
        out.append(read_form())
    return out


# ── tree extraction ──────────────────────────────────────────────────────────

def _is_list(x: Sexp) -> bool:
    return isinstance(x, list)


def _head(x: Sexp) -> Optional[str]:
    """Return the head atom of a list expression, or None if not a list/empty."""
    if isinstance(x, list) and x and isinstance(x[0], str):
        return x[0]
    return None


def _collect_lets(forms: List[Sexp]) -> Tuple[Dict[str, Sexp], Optional[Sexp]]:
    """Return (bindings, return_expr).

    Walks both ``(let $N expr)`` and a possible top-level wrapping form like
    ``(return ...)``. We don't try to be a full evaluator — we only need
    binding lookup so we can resolve ``$N`` chains down to KqpTable.
    """
    binds: Dict[str, Sexp] = {}
    ret: Optional[Sexp] = None

    def visit(form: Sexp) -> None:
        nonlocal ret
        if not _is_list(form):
            return
        h = _head(form)
        if h == "let" and len(form) >= 3 and isinstance(form[1], str):
            binds[form[1]] = form[2]
            return
        if h == "return" and len(form) >= 2:
            ret = form[1]
            return
        # Some dumps wrap everything in an outer list — recurse into children.
        for c in form[1:] if h else form:
            visit(c)

    for f in forms:
        visit(f)
    return binds, ret


def _resolve(expr: Sexp, binds: Dict[str, Sexp], depth: int = 0) -> Sexp:
    """Follow ``$N`` references through the let-table.

    Stops at depth 32 to avoid pathological cycles (shouldn't happen in
    well-formed AST, but cheap insurance).
    """
    if depth > 32:
        return expr
    if isinstance(expr, str) and expr.startswith("$") and expr in binds:
        return _resolve(binds[expr], binds, depth + 1)
    return expr


def _deep_resolve(expr: Sexp, binds: Dict[str, Sexp], depth: int = 0) -> Sexp:
    """Like _resolve but also recurses into list children so that $N references
    nested inside settings / key tuples get expanded for display.
    """
    if depth > 64:
        return expr
    expr = _resolve(expr, binds, 0)
    if isinstance(expr, list):
        return [_deep_resolve(c, binds, depth + 1) for c in expr]
    return expr


def _find_equijoin(expr: Sexp, binds: Dict[str, Sexp]) -> Optional[List[Sexp]]:
    """Locate the EquiJoin node anywhere under ``expr`` (after $-resolution)."""
    expr = _resolve(expr, binds)
    if not _is_list(expr):
        return None
    if _head(expr) == "EquiJoin":
        return expr  # type: ignore[return-value]
    for child in expr:
        if _is_list(child):
            r = _find_equijoin(child, binds)
            if r is not None:
                return r
    return None


# ── leaf descriptions (table inputs to EquiJoin) ─────────────────────────────

def _columns_from_list(node: Sexp) -> List[str]:
    """Flatten a list of string atoms (column projections)."""
    if not _is_list(node):
        return []
    out: List[str] = []
    for c in node:
        if isinstance(c, str):
            out.append(c)
    return out


def _describe_input(expr: Sexp, binds: Dict[str, Sexp]) -> Dict[str, Any]:
    """Walk an EquiJoin input expression. Returns:
        {table: str|None, columns: [str], filter: str|None, raw_head: str}

    Handles the shapes we see in practice:
      - $N                                        → resolve, recurse
      - (KqlReadTableRanges $T (Void) $cols ...)
      - (KqpTable "/path" ...)
      - (ExtractMembers <inner> '(<cols>))
      - (FlatMap <inner> (lambda '($x) (OptionalIf <pred> ...)))
    """
    info: Dict[str, Any] = {"table": None, "columns": [], "filter": None,
                            "raw_head": None}

    def walk(e: Sexp) -> None:
        e = _resolve(e, binds)
        if not _is_list(e):
            return
        h = _head(e)
        info.setdefault("raw_head", h)
        if h == "KqpTable" and len(e) >= 2 and isinstance(e[1], str):
            info["table"] = e[1]
            return
        if h == "KqlReadTableRanges" and len(e) >= 4:
            walk(e[1])  # the KqpTable handle
            cols = _columns_from_list(e[3])
            if cols:
                info["columns"] = cols
            return
        if h == "ExtractMembers" and len(e) >= 3:
            walk(e[1])
            cols = _columns_from_list(e[2])
            if cols:
                info["columns"] = cols
            return
        if h == "FlatMap" and len(e) >= 3:
            walk(e[1])
            # Try to surface the predicate body for the label.
            info["filter"] = _short_filter(e[2])
            return
        # Unknown shape — recurse into children, hoping to find a table.
        for c in e[1:]:
            if _is_list(c):
                walk(c)

    walk(expr)
    return info


def _short_filter(lam: Sexp) -> Optional[str]:
    """Best-effort one-line summary of a (lambda ... (OptionalIf <pred> ...)) body."""
    if not _is_list(lam):
        return None
    # Find the first OptionalIf anywhere inside.
    found: List[Sexp] = []

    def walk(n: Sexp) -> None:
        if found or not _is_list(n):
            return
        if _head(n) == "OptionalIf" and len(n) >= 2:
            found.append(n[1])
            return
        for c in n:
            walk(c)

    walk(lam)
    if not found:
        return None
    s = _sexp_to_compact(found[0])
    if len(s) > 60:
        s = s[:57] + "..."
    return s


def _sexp_to_compact(e: Sexp) -> str:
    if isinstance(e, str):
        return e
    return "(" + " ".join(_sexp_to_compact(c) for c in e) + ")"


# ── EquiJoin parsing ─────────────────────────────────────────────────────────
#
# EquiJoin shape:
#   (EquiJoin <input1> <input2> ... <inputK> <joinTree> <renames>)
# where:
#   <inputI>   = '(<expr> "label")
#   <joinTree> = '("Kind" <left> <right> '("Llbl" "Lcol" ...) '("Rlbl" "Rcol" ...) <settings>)
#                where <left>, <right> are either a label string OR a sub-tree
#   <renames>  = list of '("rename" "old" "new") tuples (we ignore for drawing)

JoinTree = Dict[str, Any]


def _parse_join_tree(node: Sexp, binds: Dict[str, Sexp]) -> JoinTree:
    """Recursively parse a join tree node.

    Returns:
      For a leaf reference: {"kind": "leaf", "label": str}
      For a join:           {"kind": "join", "join_kind": str,
                             "left": JoinTree, "right": JoinTree,
                             "left_keys": [(label, col), ...],
                             "right_keys": [(label, col), ...],
                             "algo": str|None, "extras": [str]}
    """
    # Join sub-trees are bound through $N (e.g. $16/$17/$18 chain) — resolve
    # before destructuring. A leaf is a label string ("ci", "n", ...) which
    # never starts with '$', so no double-resolution risk.
    node = _resolve(node, binds)
    if isinstance(node, str):
        return {"kind": "leaf", "label": node}
    if not _is_list(node) or len(node) < 5:
        return {"kind": "leaf", "label": _sexp_to_compact(node)}

    join_kind = node[0] if isinstance(node[0], str) else "?"
    left = _parse_join_tree(node[1], binds)
    right = _parse_join_tree(node[2], binds)
    left_keys = _parse_keys(node[3], binds)
    right_keys = _parse_keys(node[4], binds)

    algo: Optional[str] = None
    extras: List[str] = []
    settings_node: Sexp = _resolve(node[5], binds) if len(node) >= 6 else []
    if isinstance(settings_node, list):
        for setting in settings_node:
            # Settings can themselves be bound through $N (e.g. `$10` →
            # `(join_algo GraceJoin)`), and the values inside (e.g. the key
            # tuple in `(shuffle_lhs_by $8)`) likewise. Deep-resolve so both
            # the dispatch on key name and the compact display work.
            setting = _deep_resolve(setting, binds)
            if not _is_list(setting) or not setting:
                continue
            # Settings look like ('join_algo 'GraceJoin) or
            # ('shuffle_lhs_by '("n" "id")). The first element is the key.
            key = setting[0] if isinstance(setting[0], str) else None
            if key == "join_algo" and len(setting) >= 2 and isinstance(setting[1], str):
                algo = setting[1]
            elif key:
                # Compact representation for display in tooltip / extras
                extras.append(_sexp_to_compact(setting))
    return {
        "kind": "join",
        "join_kind": join_kind,
        "left": left,
        "right": right,
        "left_keys": left_keys,
        "right_keys": right_keys,
        "algo": algo,
        "extras": extras,
    }


def _parse_keys(node: Sexp, binds: Dict[str, Sexp]) -> List[Tuple[str, str]]:
    """Parse a key list of the shape ('lbl' 'col' 'lbl' 'col' ...).

    The key list itself is often bound through $N — resolve before flattening.
    """
    node = _resolve(node, binds)
    if not _is_list(node):
        return []
    flat = [c for c in node if isinstance(c, str)]
    out: List[Tuple[str, str]] = []
    for i in range(0, len(flat) - 1, 2):
        out.append((flat[i], flat[i + 1]))
    return out


def parse_equijoin(expr: List[Sexp], binds: Dict[str, Sexp]) -> Dict[str, Any]:
    """Top-level: returns {inputs: {label: info}, tree: JoinTree}."""
    if _head(expr) != "EquiJoin":
        raise ValueError("expected EquiJoin, got " + str(_head(expr)))
    body = expr[1:]
    # Last is the rename list, second-to-last is the join tree, the rest are inputs.
    if len(body) < 3:
        raise ValueError("EquiJoin too short")
    inputs_raw = body[:-2]
    # Resolve $N at the top-level slot too — both the join tree and the
    # rename list are commonly bound through let-vars.
    join_tree_raw = _resolve(body[-2], binds)

    inputs: Dict[str, Dict[str, Any]] = {}
    for inp in inputs_raw:
        if not _is_list(inp) or len(inp) < 2:
            continue
        label = inp[1] if isinstance(inp[1], str) else None
        if not label:
            continue
        inputs[label] = _describe_input(inp[0], binds)
    return {"inputs": inputs, "tree": _parse_join_tree(join_tree_raw, binds)}


# ── rendering ────────────────────────────────────────────────────────────────

_JOIN_COLOR = {
    "Inner": "#fff59d",
    "Left": "#fff59d",
    "Right": "#fff59d",
    "LeftSemi": "#ffe082",
    "LeftOnly": "#ffe082",
    "Cross": "#ffe082",
    "Full": "#ffd54f",
}
_LEAF_COLOR = "#c8e6c9"


def _leaf_label(label: str, info: Dict[str, Any]) -> str:
    table = info.get("table") or "?"
    short_table = table.rsplit("/", 1)[-1] if isinstance(table, str) else "?"
    rows = [f'<b>{escape(label)}</b> · {escape(short_table)}']
    cols = info.get("columns") or []
    if cols:
        # cap to keep the box small — full list is in the tooltip
        shown = cols if len(cols) <= 6 else cols[:6] + ["…"]
        rows.append(f'<font point-size="8">{escape(", ".join(shown))}</font>')
    flt = info.get("filter")
    if flt:
        rows.append(f'<font point-size="8" color="#b71c1c">{escape(flt)}</font>')
    rows.append(f'<font point-size="7" color="#777777">{escape(table)}</font>')
    inner = '<br align="left"/>'.join(rows) + '<br align="left"/>'
    return f"<{inner}>"


def _join_label(jt: JoinTree) -> str:
    kind = jt.get("join_kind", "?")
    algo = jt.get("algo") or "?"
    rows = [f'<b>{escape(kind)}Join</b>',
            f'<font point-size="9">{escape(algo)}</font>']
    extras = jt.get("extras") or []
    shuffles = [e for e in extras if "shuffle_" in e]
    for s in shuffles:
        rows.append(f'<font point-size="7" color="#555555">{escape(s)}</font>')
    inner = '<br/>'.join(rows)
    return f"<{inner}>"


def _edge_label(keys: List[Tuple[str, str]]) -> str:
    if not keys:
        return ""
    return "\n".join(f"{lbl}.{col}" for lbl, col in keys)


def build_graph(parsed: Dict[str, Any], *, title: str = "",
                rankdir: str = "LR", dpi: int = 300) -> graphviz.Digraph:
    g = graphviz.Digraph("ast_join", format="svg")
    # dpi controls raster (png/jpg) sharpness; SVG ignores it but viewers that
    # rasterize SVG (e.g. pasting into Slides/Word) honor the embedded hint.
    g.attr(rankdir=rankdir, splines="polyline", nodesep="0.15",
           ranksep="0.35", bgcolor="white", dpi=str(dpi))
    if title:
        g.attr(label=title, labelloc="t", fontsize="11")
    g.attr("node", shape="box", style="filled,rounded",
           fontname="Helvetica", fontsize="9", margin="0.06,0.03")
    g.attr("edge", arrowsize="0.6", color="#555555", fontsize="8",
           fontname="Helvetica")

    counter = [0]
    inputs: Dict[str, Dict[str, Any]] = parsed["inputs"]

    # Each leaf-label may be referenced multiple times in the tree (rare for
    # well-formed EquiJoin, but cheap to handle): emit one node per occurrence
    # so the tree shape stays a tree.
    def emit(node: JoinTree) -> str:
        counter[0] += 1
        nid = f"n{counter[0]}"
        if node["kind"] == "leaf":
            label = node["label"]
            info = inputs.get(label, {})
            attrs = {
                "label": _leaf_label(label, info),
                "fillcolor": _LEAF_COLOR,
                "tooltip": _leaf_tooltip(label, info),
            }
            g.node(nid, **attrs)
            return nid

        color = _JOIN_COLOR.get(node["join_kind"], "#fff59d")
        attrs = {
            "label": _join_label(node),
            "fillcolor": color,
            "tooltip": "\n".join(node.get("extras") or []),
        }
        g.node(nid, **attrs)
        lid = emit(node["left"])
        rid = emit(node["right"])
        g.edge(lid, nid, label=_edge_label(node.get("left_keys") or []))
        g.edge(rid, nid, label=_edge_label(node.get("right_keys") or []))
        return nid

    emit(parsed["tree"])
    return g


def _leaf_tooltip(label: str, info: Dict[str, Any]) -> str:
    parts = [f"label: {label}",
             f"table: {info.get('table')}",
             f"columns: {info.get('columns')}"]
    if info.get("filter"):
        parts.append(f"filter: {info.get('filter')}")
    return "\n".join(parts)


def draw_ast(text: str, out: str, *, fmt: Iterable[str] = ("svg",),
             title: str = "", rankdir: str = "LR",
             dpi: int = 300) -> List[Path]:
    forms = parse_sexp(text)
    binds, ret = _collect_lets(forms)
    # Search both the explicit return and the top-level forms for an EquiJoin.
    eq: Optional[List[Sexp]] = None
    if ret is not None:
        eq = _find_equijoin(ret, binds)
    if eq is None:
        for f in forms:
            eq = _find_equijoin(f, binds)
            if eq is not None:
                break
    if eq is None:
        raise SystemExit("no EquiJoin found in input AST")
    parsed = parse_equijoin(eq, binds)
    g = build_graph(parsed, title=title, rankdir=rankdir, dpi=dpi)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for f in fmt:
        p = g.render(filename=out_path.name,
                     directory=str(out_path.parent or "."),
                     format=f, cleanup=True)
        written.append(Path(p))
    return written


# ── CLI ──────────────────────────────────────────────────────────────────────

def _main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    p.add_argument("input", help="path to AST text file, or '-' for stdin")
    p.add_argument("-o", "--out", default=None,
                   help="output basename without extension (default: <input stem>)")
    p.add_argument("--fmt", default="png",
                   help="comma-separated formats: svg, png, pdf (default: png)")
    p.add_argument("--rankdir", default="TB",
                   choices=("BT", "TB", "LR", "RL"),
                   help="tree direction (default: TB)")
    p.add_argument("--title", default=None,
                   help="title to render above the tree (default: input filename)")
    p.add_argument("--dpi", type=int, default=300,
                   help="DPI for raster outputs (png/jpg). Default 300; bump to "
                        "600 for print-quality. SVG itself is vector, but the "
                        "dpi hint is honored by tools that rasterize it.")
    args = p.parse_args()

    if args.input == "-":
        text = sys.stdin.read()
        base_out = args.out or "ast"
        title = args.title or "(stdin)"
    else:
        in_path = Path(args.input)
        text = in_path.read_text()
        base_out = args.out or str(in_path.with_suffix(""))
        title = args.title or in_path.name

    fmts = [s.strip() for s in args.fmt.split(",") if s.strip()]
    written = draw_ast(text, base_out, fmt=fmts, title=title,
                       rankdir=args.rankdir, dpi=args.dpi)
    for w in written:
        logger.info("%s", w)
        print(w)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    _main()

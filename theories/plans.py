from pathlib import Path
import logging
import re

import sqlglot
from sqlglot import exp

from hints import CardHint

from .itherory import ITheory

from draw_plan import draw_plan

logger = logging.getLogger(__name__)


_PRAGMA_RE = re.compile(r"(?im)^\s*PRAGMA[^;]*;\s*")
_LINE_COMMENT_RE = re.compile(r"(?m)^\s*--.*$")


def _split_pragmas(sql: str) -> tuple[list[str], str]:
    pragmas = [p.strip() for p in _PRAGMA_RE.findall(sql)]
    body = _PRAGMA_RE.sub("", sql)
    body = _LINE_COMMENT_RE.sub("", body).strip()
    return pragmas, body


def _referenced_aliases(node) -> set[str]:
    refs: set[str] = set()
    for col in node.find_all(exp.Column):
        if col.table:
            refs.add(col.table)
    return refs


def _table_alias(t: exp.Table) -> str:
    return t.alias or t.name


def _split_and(node) -> list:
    if node is None:
        return []
    return list(node.flatten()) if isinstance(node, exp.And) else [node]


def _paren_under_not(node):
    for n in list(node.find_all(exp.Not)):
        inner = n.this
        if inner is None or isinstance(inner, exp.Paren):
            continue
        n.set("this", exp.Paren(this=inner.copy()))
    return node


def _format_table(t: exp.Table) -> str:
    if t.alias and t.alias != t.name:
        return f"{t.name} AS {t.alias}"
    return t.name


def _predicate_keepable(pred, labels: set[str]) -> bool:
    refs = _referenced_aliases(pred)
    return refs.issubset(labels)


def prune_select(select: exp.Select, labels: set[str]) -> str | None:
    tables: list[exp.Table] = []
    predicates: list = []

    from_ = select.args.get("from_")
    if from_ is not None and isinstance(from_.this, exp.Table):
        tables.append(from_.this)
    for join in select.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            tables.append(join.this)
        on = join.args.get("on")
        if on is not None:
            predicates.extend(_split_and(on))

    where = select.args.get("where")
    if where is not None:
        predicates.extend(_split_and(where.this))

    kept_tables = [t for t in tables if _table_alias(t) in labels]
    if not kept_tables:
        logger.warning("no tables left after pruning by labels=%s", labels)
        return None

    kept_aliases = {_table_alias(t) for t in kept_tables}
    missing = labels - kept_aliases
    if missing:
        logger.warning("labels not found in query: %s", missing)

    kept_preds = [p for p in predicates if _predicate_keepable(p, kept_aliases)]

    from_clause = ", ".join(_format_table(t) for t in kept_tables)
    where_clause = ""
    if kept_preds:
        parts = []
        for p in kept_preds:
            s = _paren_under_not(p.copy()).sql()
            if isinstance(p, exp.Or):
                s = f"({s})"
            parts.append(s)
        where_clause = "\nWHERE " + " AND ".join(parts)

    return f"SELECT COUNT(*) AS cnt\nFROM {from_clause}{where_clause}"


def prune_sql_by_labels(sql: str, labels: list[str]) -> str | None:
    label_set = set(labels)
    pragmas, body = _split_pragmas(sql)
    if not body:
        return None

    tree = sqlglot.parse_one(body)
    if not isinstance(tree, exp.Select):
        logger.error("top-level statement is not SELECT: %s", type(tree).__name__)
        return None

    pruned = prune_select(tree, label_set)
    if pruned is None:
        return None

    out = []
    out.extend(pragmas)
    if not any("AnsiImplicitCrossJoin" in p for p in pragmas):
        out.append("PRAGMA AnsiImplicitCrossJoin;")
    out.append(pruned + ";")
    return "\n".join(out) + "\n"


class PlansTheory(ITheory):
    subs_to_draw = list[str] | None

    @classmethod
    def get_name(cls):
        return "PlansTheory"

    def __init__(self, providers, working_dir, settings: dict):
        super().__init__(providers=providers, working_dir=working_dir)
        self.subs_to_draw = settings.get("subs_to_draw")
        self.verbose = settings.get("verbose", False)

    def run(self, query_name, sql: Path):
        self.draw_plan(query_name, sql)
        self.draw_real_plan(query_name, sql)
        self.draw_subplans(query_name, sql)

    def draw_real_plan(self, query_name: str, sql: Path):
        hints = self.providers.hints_provider.run_query(query_name, sql)
        if hints is None:
            return
        dir = self.working_dir / "plans"
        dir.mkdir(exist_ok=True)
        self._draw_real_plan(sql, query_name, [], dir / (query_name + "_real"))
        self._draw_real_plan(
            sql, query_name, hints, dir / (query_name + "_real_hinted")
        )

    def _draw_real_plan(
        self, sql: Path, query_name: str, hints: list[CardHint], write_to: Path
    ):
        plan = self.providers.exec_provider.get_single_result(
            query_name=query_name, sql=sql, hints=hints
        )
        if plan is None:
            return
        plan = plan.plan
        files = draw_plan(
            plan["SimplifiedPlan"],
            write_to,
            rankdir="TB",
            full_plan=plan["Plan"],
        )
        if self.verbose:
            print("plan at", files[0])

    def draw_plan(self, query_name: str, sql: Path):
        hints = self.providers.hints_provider.run_query(query_name, sql)
        if hints is None:
            return
        dir = self.working_dir / "plans"
        dir.mkdir(exist_ok=True)
        self._draw_plans({query_name: sql.read_text()}, dir, query_name)
        self._draw_plans_with_hints({query_name: sql.read_text()}, dir, query_name, sql)

    def draw_subplans(self, query_name: str, sql: Path):
        subs = self.extract_all_sub_sqls(query_name, sql)
        to_draw = self.subs_to_draw
        if to_draw is None:
            to_draw = set(subs.keys())
        subs = {key: value for key, value in subs.items() if key in to_draw}
        all_query_subs_dir = self.working_dir / "subplans"
        all_query_subs_dir.mkdir(exist_ok=True)
        subs_dir = all_query_subs_dir / query_name
        subs_dir.mkdir(exist_ok=True)
        self._save_sqls(subs, subs_dir)
        self._draw_plans(subs, subs_dir, query_name)
        self._draw_plans_with_hints(subs, subs_dir, query_name, sql)

    def _save_sqls(self, subs: dict[str, str], path: Path):
        for labels, sub in subs.items():
            file = path / (labels + ".sql")
            file.write_text(sub)
            if self.verbose:
                print("sql at", file)
        logger.info("saved %d sqls", len(subs))

    def _draw_plans(self, subs: dict[str, str], path: Path, query_name: str):
        for labels, sub in subs.items():
            plan = self.providers.explain_provider.get_plan(
                query_name=query_name, sql=sub, hints=[]
            )
            if plan is None:
                continue
            files = draw_plan(
                plan["SimplifiedPlan"],
                path / labels,
                rankdir="TB",
                full_plan=plan["Plan"],
            )
            if self.verbose:
                print("plan at", files[0])
        logger.info("drawn %d plans", len(subs))

    def _draw_plans_with_hints(
        self, subs: dict[str, str], path: Path, query_name: str, sql: Path
    ):
        hints = self.providers.hints_provider.run_query(query_name=query_name, sql=sql)
        if not hints:
            return
        for labels, sub in subs.items():
            plan = self.providers.explain_provider.get_plan(
                query_name=query_name, sql=sub, hints=hints
            )
            if plan is None:
                continue
            files = draw_plan(plan["Plan"], path / (labels + "_hinted"), rankdir="TB")
            if self.verbose:
                print("hinted plan at", files[0])
        logger.info("drawn %d hinted plans", len(subs))

    def finish(self):
        pass

    def extract_all_sub_sqls(self, query_name: str, sql: Path) -> dict[str, str]:
        hints = self.providers.hints_provider.run_query(query_name=query_name, sql=sql)
        if not hints:
            return {}
        subs = {}
        for hint in hints:
            # by default build only broken ones
            if hint.t_cost > 0:
                continue
            labels = hint.labels
            new_sql = prune_sql_by_labels(sql.read_text(), labels)
            if new_sql is not None:
                subs["_".join(labels)] = new_sql
        return subs

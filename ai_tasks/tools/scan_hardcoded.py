#!/usr/bin/env python3
"""Scan production code for hard-coded market data and invented provenance.

The scanner is deliberately simple and conservative. It flags candidates; a
human (or reviewer) decides. Legitimate structural cases are recorded in an
allowlist file with a one-line justification, so new hard-coding stands out.

Rules (default mode)
  TICKER_BRANCH     comparing a ticker-like variable to a literal symbol
                    (e.g. ``if ticker == "NVDA":``)
  DATE_LITERAL      a literal calendar date such as "2026-11-18"
  MONEY_LITERAL     a literal money / percentage-range figure inside a string,
                    e.g. "$112.00B", "1080 亿美元", "47%–48%"
  SOURCE_CLAIM      a string that names a specific outside source as the origin
                    of data (Reuters, CNBC, "官方公告", "Investor Relations" ...)
  BUILTIN_DATA      a module-level name starting with _BUILTIN_ / _FALLBACK_
                    that holds a literal dict or list

Extra in --strict mode
  BUILTIN_DATA      also any module- or class-level name that *contains*
                    FALLBACK / BUILTIN / BASELINE / HARDCODED / SNAPSHOT / SEED
  NUMERIC_TABLE     a module- or class-level literal container holding five or
                    more non-trivial numeric constants (a hidden data table)
  NUMERIC_FALLBACK  ``<expr> or <number>`` where the number is not 0 / 1 / -1
                    (a made-up value used when real data is missing)
  MAGIC_FLOAT       a float literal that looks like a market figure (three or
                    more decimals below 1, e.g. 0.0412, or a magnitude of 1e9
                    and up) assigned to a name, returned, used as a dict value
                    or as a parameter default. Tolerances in comparisons are
                    not flagged.
  Allowlist entries must name the enclosing function (4-field form); 3-field
  entries are ignored, so one entry cannot cover a whole file.

Usage
  python ai_tasks/tools/scan_hardcoded.py                    # scan tradingagents/
  python ai_tasks/tools/scan_hardcoded.py --allowlist ai_tasks/tools/allowlist.txt
  python ai_tasks/tools/scan_hardcoded.py --strict --allowlist ai_tasks/tools/allowlist_strict.txt
  python ai_tasks/tools/scan_hardcoded.py --json             # machine readable
  python ai_tasks/tools/scan_hardcoded.py --summary          # counts only
  python ai_tasks/tools/scan_hardcoded.py --exclude tradingagents/compare_flow.py

Exit status is 1 when any finding is not covered by the allowlist.

Allowlist format (one per line, '#' comments allowed):
  <relative/path.py>::<RULE>::<literal>                 # justification
  <relative/path.py>::<RULE>::<literal>::<scope>        # justification
<scope> is the dotted name of the enclosing function or class as printed by
the scanner (``<module>`` for module level). A justification after '#' is
required; entries without one are ignored.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

TICKER_VAR = re.compile(
    r"\b(ticker|tkr|sym|symbol|entity|canonical|instrument|ticker_u|ticker_upper|"
    r"raw_ticker|target_ticker|other_ticker)\w*\b",
    re.I,
)
SYMBOL_LITERAL = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
DATE_RE = re.compile(r"\b(19|20)\d{2}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
MONEY_RES = [
    re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:B|M|T|K|bn|mn|billion|million|trillion)\b"),
    re.compile(r"\d[\d,]*(?:\.\d+)?\s?(?:万亿|亿|万)\s?(?:美元|元|港元|人民币)"),
    re.compile(r"\d+(?:\.\d+)?\s?%\s?[–\-~至]\s?\d+(?:\.\d+)?\s?%"),
]
SOURCE_RE = re.compile(
    r"(Reuters|CNBC|Bloomberg|MacRumors|WSJ|Wall Street Journal|"
    r"Investor Relations|官方新闻稿|官方公告|电话会报道|IR 官方)",
    re.I,
)
BUILTIN_NAME_DEFAULT = re.compile(r"^_(BUILTIN|FALLBACK)_")
BUILTIN_NAME_STRICT = re.compile(r"(FALLBACK|BUILTIN|BASELINE|HARDCODED|SNAPSHOT|SEED)", re.I)
TRIVIAL_NUMBERS = {0, 1, -1}
NUMERIC_TABLE_MIN = 5
TOLERANCE_NAME = re.compile(r"(tol|eps|epsilon|threshold|limit|timeout|precision)", re.I)


def _looks_like_market_float(node: ast.AST, source: str) -> bool:
    if not (isinstance(node, ast.Constant) and isinstance(node.value, float)):
        return False
    text = (ast.get_source_segment(source, node) or "").replace("_", "")
    value = abs(node.value)
    if value >= 1e9:
        return True
    if "e" in text.lower() or "." not in text:
        return False
    decimals = len(text.split(".", 1)[1])
    return 0 < value < 1 and decimals >= 3


def _magic_float_context(node: ast.AST, parents: dict) -> str | None:
    """Return the name/context a float is bound to, or None if it is not a binding."""
    parent = parents.get(node)
    if isinstance(parent, ast.UnaryOp):
        node, parent = parent, parents.get(parent)
    if isinstance(parent, ast.Dict) and node in parent.values:
        holder = parents.get(parent)
        while isinstance(holder, (ast.Dict, ast.List, ast.Tuple)):
            holder = parents.get(holder)
        if isinstance(holder, (ast.Return, ast.Assign, ast.AnnAssign)):
            return "dict value"
        return None
    if isinstance(parent, ast.Assign) and parent.value is node:
        names = [t.id for t in parent.targets if isinstance(t, ast.Name)]
        return names[0] if names else "assignment"
    if isinstance(parent, ast.AnnAssign) and parent.value is node:
        return parent.target.id if isinstance(parent.target, ast.Name) else "assignment"
    if isinstance(parent, ast.Return):
        return "return"
    if isinstance(parent, ast.arguments) and node in (parent.defaults + parent.kw_defaults):
        args = parent.posonlyargs + parent.args
        if node in parent.defaults:
            arg = args[len(args) - len(parent.defaults) + parent.defaults.index(node)]
        else:
            arg = parent.kwonlyargs[parent.kw_defaults.index(node)]
        return arg.arg
    return None


def _is_docstring(node: ast.AST, parents: dict) -> bool:
    parent = parents.get(node)
    if not isinstance(parent, ast.Expr):
        return False
    holder = parents.get(parent)
    body = getattr(holder, "body", None)
    return isinstance(body, list) and body and body[0] is parent


def _string_parts(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.JoinedStr):
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                yield value.value


def _symbols_in(node: ast.AST) -> list[str]:
    values = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        values = [node.value]
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = [e.value for e in node.elts
                  if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return [v for v in values if SYMBOL_LITERAL.match(v)]


def _number(node: ast.AST):
    """Numeric value of a literal (including a unary minus), else None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _number(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    return None


def _count_numbers(node: ast.AST) -> int:
    count = 0
    for sub in ast.walk(node):
        if isinstance(sub, ast.UnaryOp):
            continue  # its operand is counted once below
        value = _number(sub)
        if value is not None and value not in TRIVIAL_NUMBERS:
            count += 1
    return count


def _scopes(tree: ast.AST) -> dict:
    """Map every node to the dotted name of its enclosing function/class."""
    scope_of: dict = {}

    def visit(node, scope):
        scope_of[node] = scope
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = child.name if scope == "<module>" else f"{scope}.{child.name}"
                scope_of[child] = scope
                for grandchild in ast.iter_child_nodes(child):
                    visit(grandchild, inner)
            else:
                visit(child, scope)

    visit(tree, "<module>")
    return scope_of


def scan_file(path: Path, root: Path, strict: bool = False) -> list[dict]:
    rel = path.relative_to(root).as_posix()
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (SyntaxError, UnicodeDecodeError) as exc:
        return [{"file": rel, "line": 0, "rule": "PARSE_ERROR", "literal": str(exc),
                 "snippet": "", "scope": "<module>"}]
    lines = source.splitlines()
    parents: dict = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    scope_of = _scopes(tree)

    findings: list[dict] = []
    seen: set = set()

    def add(node, rule, literal):
        line = getattr(node, "lineno", 0)
        key = (line, rule, literal)
        if key in seen:
            return
        seen.add(key)
        snippet = lines[line - 1].strip() if 0 < line <= len(lines) else ""
        findings.append({"file": rel, "line": line, "rule": rule, "literal": literal,
                         "snippet": snippet[:160], "scope": scope_of.get(node, "<module>")})

    builtin_name = BUILTIN_NAME_STRICT if strict else BUILTIN_NAME_DEFAULT

    for node in ast.walk(tree):
        # TICKER_BRANCH
        if isinstance(node, ast.Compare):
            left_src = ast.get_source_segment(source, node.left) or ""
            if TICKER_VAR.search(left_src):
                for op, comp in zip(node.ops, node.comparators, strict=False):
                    if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                        for sym in _symbols_in(comp):
                            add(node, "TICKER_BRANCH", sym)
        # BUILTIN_DATA / NUMERIC_TABLE (module level; class level too in strict mode)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            holder = parents.get(node)
            at_top = isinstance(holder, ast.Module) or (strict and isinstance(holder, ast.ClassDef))
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if at_top and isinstance(value, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
                names = [t.id for t in targets if isinstance(t, ast.Name)]
                flagged = False
                for name in names:
                    if builtin_name.search(name):
                        add(node, "BUILTIN_DATA", name)
                        flagged = True
                if strict and not flagged and names and _count_numbers(value) >= NUMERIC_TABLE_MIN:
                    add(node, "NUMERIC_TABLE", names[0])
        # NUMERIC_FALLBACK (strict): `<expr> or <number>`
        if strict and isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            last = _number(node.values[-1])
            if last is not None and last not in TRIVIAL_NUMBERS:
                add(node, "NUMERIC_FALLBACK", repr(last))
        # MAGIC_FLOAT (strict): a market-looking float bound to a name/return/default
        if strict and _looks_like_market_float(node, source):
            context = _magic_float_context(node, parents)
            if context and not TOLERANCE_NAME.search(context):
                container = parents.get(node)
                in_table = False
                while container is not None and not isinstance(container, ast.stmt):
                    container = parents.get(container)
                if isinstance(container, (ast.Assign, ast.AnnAssign)) \
                        and isinstance(parents.get(container), ast.Module) \
                        and isinstance(container.value, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
                    in_table = True  # already reported as BUILTIN_DATA / NUMERIC_TABLE
                if not in_table:
                    add(node, "MAGIC_FLOAT", ast.get_source_segment(source, node) or repr(node.value))
        # String-based rules
        if isinstance(node, (ast.Constant, ast.JoinedStr)):
            if isinstance(node, ast.Constant) and not isinstance(node.value, str):
                continue
            if isinstance(parents.get(node), ast.JoinedStr):
                continue  # handled via the parent JoinedStr
            if _is_docstring(node, parents):
                continue
            for text in _string_parts(node):
                for m in DATE_RE.finditer(text):
                    add(node, "DATE_LITERAL", m.group(0))
                for rx in MONEY_RES:
                    for m in rx.finditer(text):
                        add(node, "MONEY_LITERAL", m.group(0).strip())
                for m in SOURCE_RE.finditer(text):
                    add(node, "SOURCE_CLAIM", m.group(0))
    return findings


def load_allowlist(path: Path | None) -> tuple[set, set]:
    """Return (file-wide entries, function-scoped entries)."""
    wide, scoped = set(), set()
    if not path or not path.exists():
        return wide, scoped
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "#" not in line:
            continue  # a justification is mandatory
        entry, justification = line.split("#", 1)
        if not justification.strip():
            continue
        parts = [p.strip() for p in entry.strip().split("::")]
        if len(parts) == 3:
            wide.add(tuple(parts))
        elif len(parts) == 4:
            scoped.add(tuple(parts))
    return wide, scoped


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".", help="repository root (default: cwd)")
    parser.add_argument("--package", default="tradingagents", help="directory to scan")
    parser.add_argument("--allowlist", default=None)
    parser.add_argument("--exclude", action="append", default=[],
                        help="relative file path to skip; repeatable")
    parser.add_argument("--strict", action="store_true",
                        help="extra rules; only function-scoped allowlist entries count")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    target = root / args.package
    excluded = {Path(e).as_posix() for e in args.exclude}
    files = sorted(p for p in target.rglob("*.py")
                   if "__pycache__" not in p.parts
                   and p.relative_to(root).as_posix() not in excluded)
    findings = [f for p in files for f in scan_file(p, root, strict=args.strict)]
    wide, scoped = load_allowlist(Path(args.allowlist) if args.allowlist else None)
    for f in findings:
        key = (f["file"], f["rule"], f["literal"])
        in_scope = key + (f["scope"],) in scoped
        f["allowed"] = in_scope if args.strict else (in_scope or key in wide)
    open_findings = [f for f in findings if not f["allowed"]]

    if args.json:
        print(json.dumps(findings, ensure_ascii=False, indent=2))
    else:
        counts: dict = {}
        for f in open_findings:
            counts.setdefault(f["rule"], 0)
            counts[f["rule"]] += 1
        if not args.summary:
            for f in open_findings:
                print(f"{f['file']}:{f['line']}: {f['rule']}: {f['literal']!r} "
                      f"[{f['scope']}]  | {f['snippet']}")
            print()
        total_allowed = sum(1 for f in findings if f["allowed"])
        mode = " (strict)" if args.strict else ""
        print(f"Scanned {len(files)} files{mode}. Open findings: {len(open_findings)} "
              f"(allowlisted: {total_allowed}).")
        for rule in sorted(counts):
            print(f"  {rule}: {counts[rule]}")
    return 1 if open_findings else 0


if __name__ == "__main__":
    sys.exit(main())

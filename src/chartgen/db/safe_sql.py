"""Validation for model-generated SQL.

This is the *fourth* of four layers, and the only one an attacker could hope to
talk past. The others are structural and live in the database:

  1. the ``chartgen_ro`` role holds SELECT and nothing else
  2. ``default_transaction_read_only = on`` refuses writes server-side
  3. ``statement_timeout = 15s`` bounds a runaway query
  4. this validator

The ordering matters because a regex blocklist is not a security boundary. SQL
has too many ways to express the same thing, comments nest, string literals can
contain anything, and a determined prompt injection will eventually find a
phrasing that passes. So this layer's real jobs are to **fail fast with a useful
message** when the model emits something wrong, and to **enforce the things the
role cannot express** -- a single statement, a row limit, and only the curated
views.

If this file were the only protection, the design would be wrong. It is not; the
role is. That is what makes it acceptable to treat the model's output as
ordinary untrusted input rather than as a threat requiring a parser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Only these relations may be queried. Everything the specialist needs is a
#: curated view; the base tables are deliberately excluded so a generated query
#: cannot wander into un-deduplicated facts and silently double-count a
#: restated year.
ALLOWED_RELATIONS: frozenset[str] = frozenset({
    "v_annual_metrics",
    "v_facts_latest",
    "v_chunks",
    "v_coverage",
    "companies",
    "metric_map",
})

#: Statement types that must never appear. The role already refuses them; this
#: turns a confusing permission error into a clear message naming the keyword.
FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "insert", "update", "delete", "drop", "truncate", "alter", "create",
    "grant", "revoke", "copy", "vacuum", "analyze", "reindex", "cluster",
    "comment", "security", "call", "do", "merge", "refresh", "listen",
    "notify", "lock", "set", "reset", "discard", "prepare", "execute",
    "deallocate", "declare", "fetch", "move", "close", "begin", "commit",
    "rollback", "savepoint", "start",
)

#: Functions that read the filesystem, reach the network, or escalate. Not
#: reachable by the read-only role, but worth naming explicitly.
FORBIDDEN_FUNCTIONS: tuple[str, ...] = (
    "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
    "lo_import", "lo_export", "dblink", "pg_sleep", "pg_terminate_backend",
    "pg_cancel_backend", "current_setting", "set_config", "query_to_xml",
    "pg_logical_emit_message",
)


class UnsafeSQL(ValueError):
    """The generated SQL was rejected before reaching the database."""


@dataclass
class ValidationResult:
    sql: str
    relations: list[str] = field(default_factory=list)
    had_limit: bool = False
    limit_applied: int | None = None
    warnings: list[str] = field(default_factory=list)


def strip_sql_comments(sql: str) -> str:
    """Remove ``--`` and ``/* */`` comments without touching string literals.

    Done with a small scanner rather than a regex because a regex cannot track
    whether it is inside a quoted string, and ``'-- not a comment'`` is a legal
    literal. Dollar-quoted strings are handled too: the read-only role could not
    execute a function body, but a ``$$...$$`` literal would otherwise confuse
    the comment stripper into removing real SQL.
    """
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if ch == "'":
            out.append(ch)
            i += 1
            while i < n:
                out.append(sql[i])
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":  # escaped quote
                        out.append(sql[i + 1])
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue

        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                out.append(sql[i])
                if sql[i] == '"':
                    i += 1
                    break
                i += 1
            continue

        if ch == "$":
            tag = re.match(r"\$[A-Za-z_0-9]*\$", sql[i:])
            if tag:
                marker = tag.group(0)
                end = sql.find(marker, i + len(marker))
                if end == -1:
                    out.append(sql[i:])
                    break
                out.append(sql[i : end + len(marker)])
                i = end + len(marker)
                continue

        if ch == "-" and nxt == "-":
            nl = sql.find("\n", i)
            i = n if nl == -1 else nl
            continue

        if ch == "/" and nxt == "*":
            depth, i = 1, i + 2
            while i < n and depth:
                if sql.startswith("/*", i):
                    depth += 1
                    i += 2
                elif sql.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _mask_literals(sql: str) -> str:
    """Blank out string literals so keyword scanning cannot be fooled by text.

    Without this, a legitimate query filtering on a company named 'Delete Inc'
    would be rejected, and conversely a keyword hidden in a literal would be
    mis-flagged. Replaced with same-length spaces so offsets stay usable.
    """
    out = list(sql)
    i, n = 0, len(sql)
    while i < n:
        if sql[i] == "'":
            j = i + 1
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    break
                j += 1
            for k in range(i, min(j + 1, n)):
                out[k] = " "
            i = j + 1
            continue
        i += 1
    return "".join(out)


def extract_sql(raw: str) -> str:
    """Pull SQL out of a model response.

    Models wrap SQL in fences, prefix it with prose, and append explanations
    even when told not to. Rather than demanding clean output, take the fenced
    block when present and otherwise slice from the first SELECT/WITH.
    """
    if not raw or not raw.strip():
        raise UnsafeSQL("the model returned an empty response")

    fenced = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.S | re.I)
    body = fenced.group(1) if fenced else raw

    match = re.search(r"\b(with|select)\b", body, re.I)
    if match is None:
        preview = raw.strip()[:160]
        raise UnsafeSQL(
            f"no SELECT or WITH found in the model response: {preview!r}"
        )
    return body[match.start() :].strip().rstrip(";").strip()


def validate_sql(
    raw: str,
    *,
    allowed_relations: frozenset[str] = ALLOWED_RELATIONS,
    row_limit: int = 500,
    enforce_limit: bool = True,
) -> ValidationResult:
    """Validate and normalise generated SQL, or raise ``UnsafeSQL``."""
    sql = extract_sql(raw)
    stripped = strip_sql_comments(sql).strip().rstrip(";").strip()
    if not stripped:
        raise UnsafeSQL("the statement was empty after removing comments")

    masked = _mask_literals(stripped)

    # One statement only. A stray semicolon with anything after it is rejected
    # rather than silently truncated, because truncating changes the query's
    # meaning without telling anyone.
    if ";" in masked.rstrip(";"):
        raise UnsafeSQL(
            "multiple statements are not allowed; found a ';' inside the query"
        )

    lowered = masked.lower()
    if not re.match(r"^\s*(select|with)\b", lowered):
        first = stripped.split(None, 1)[0] if stripped.split() else "?"
        raise UnsafeSQL(
            f"only SELECT (or WITH ... SELECT) is allowed; statement starts with {first!r}"
        )

    for keyword in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", lowered):
            # INTO is the one that sneaks past a "starts with SELECT" check:
            # SELECT ... INTO creates a table.
            raise UnsafeSQL(f"forbidden keyword {keyword.upper()!r} in generated SQL")
    if re.search(r"\binto\b", lowered):
        raise UnsafeSQL("SELECT ... INTO is a write; not allowed")

    for func in FORBIDDEN_FUNCTIONS:
        if re.search(rf"\b{func}\s*\(", lowered):
            raise UnsafeSQL(f"forbidden function {func}() in generated SQL")

    # Relation allow-list. Names after FROM and JOIN, ignoring CTE names, which
    # are defined inside the query and are therefore safe by construction.
    cte_names = {m.lower() for m in re.findall(r"\b(\w+)\s+as\s*\(", lowered)}
    referenced = {
        name.lower()
        for name in re.findall(r"\b(?:from|join)\s+([A-Za-z_][\w.]*)", lowered)
    }
    relations = sorted(referenced - cte_names)
    for relation in relations:
        bare = relation.split(".")[-1]
        if bare not in allowed_relations:
            raise UnsafeSQL(
                f"relation {relation!r} is not permitted. Query one of: "
                f"{', '.join(sorted(allowed_relations))}. "
                f"Numeric questions should use v_annual_metrics."
            )

    # Row limit. Applied when absent rather than rejected, because the model
    # forgetting a LIMIT is the single most common harmless mistake and failing
    # the whole query over it wastes a generation round-trip.
    warnings: list[str] = []
    had_limit = bool(re.search(r"\blimit\s+\d+", lowered))
    limit_applied: int | None = None
    final = stripped
    if enforce_limit:
        if not had_limit:
            final = f"{stripped}\nLIMIT {row_limit}"
            limit_applied = row_limit
            warnings.append(f"no LIMIT in generated SQL; appended LIMIT {row_limit}")
        else:
            found = int(re.search(r"\blimit\s+(\d+)", lowered).group(1))
            if found > row_limit:
                final = re.sub(
                    r"\blimit\s+\d+", f"LIMIT {row_limit}", stripped, flags=re.I
                )
                limit_applied = row_limit
                warnings.append(f"LIMIT {found} exceeded the cap; reduced to {row_limit}")

    if not relations:
        warnings.append("no FROM clause detected; the query may not read any table")

    return ValidationResult(
        sql=final,
        relations=relations,
        had_limit=had_limit,
        limit_applied=limit_applied,
        warnings=warnings,
    )

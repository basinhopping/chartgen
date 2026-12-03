"""A DB-API-ish connection backed by the ``psql`` binary.

Exists so the SQL path can be tested against a real PostgreSQL server on a
machine where the ``db`` extra (psycopg) is not installed. It implements just
enough of the connection/cursor protocol for ``chartgen.db.engine.fetch_dicts``
and the SQL specialist: ``cursor()``, ``execute()``, ``fetchall()``,
``description`` and ``close()``.

This is a test utility, not a driver. It shells out per query, does no parameter
binding beyond simple literal substitution, and must never be used by the
application. It is here because testing generated SQL against a mock proves
nothing: the whole point is that the SQL runs against the real schema, with the
real views, under the real read-only role.
"""

from __future__ import annotations

import csv
import io
import subprocess
from typing import Any, Sequence


class PsqlError(RuntimeError):
    pass


class _Cursor:
    def __init__(self, conn: "PsqlConnection"):
        self._conn = conn
        self._rows: list[tuple] = []
        self._names: list[str] = []
        self._consumed = False

    @property
    def description(self):
        if not self._names:
            return None
        return [(name, None, None, None, None, None, None) for name in self._names]

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        if params:
            sql = _inline_params(sql, params)
        # Statements with no result set (SET, etc.) still go through psql.
        out = self._conn._run(sql)
        self._names, self._rows = out
        self._consumed = False

    def fetchall(self) -> list[tuple]:
        self._consumed = True
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def close(self) -> None:
        self._rows, self._names = [], []

    def __enter__(self) -> "_Cursor":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


class PsqlConnection:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5433,
        user: str = "pgtest",
        dbname: str = "chartgen_test",
        password: str | None = None,
        run_as: str | None = None,
        psql: str = "psql",
    ):
        self.host, self.port, self.user, self.dbname = host, port, user, dbname
        self.password, self.run_as, self.psql = password, run_as, psql
        self.closed = False
        self.queries: list[str] = []

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def close(self) -> None:
        self.closed = True

    def _run(self, sql: str) -> tuple[list[str], list[tuple]]:
        self.queries.append(sql)
        # --csv gives a parseable result with a header row; -A/-t would lose the
        # column names that `description` must report.
        args = [
            self.psql, "-h", self.host, "-p", str(self.port), "-U", self.user,
            "-d", self.dbname, "-v", "ON_ERROR_STOP=1", "--csv", "-c", sql,
        ]
        if self.run_as:
            quoted = " ".join(_shell_quote(a) for a in args)
            prefix = f"PGPASSWORD={_shell_quote(self.password or '')} " if self.password else ""
            cmd = ["su", self.run_as, "-c", prefix + quoted]
        else:
            cmd = args

        env = {"PATH": "/usr/bin:/bin:/usr/local/bin"}
        if self.password and not self.run_as:
            env["PGPASSWORD"] = self.password

        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
        if proc.returncode != 0:
            raise PsqlError((proc.stderr or proc.stdout).strip()[:600])

        text = proc.stdout.strip()
        if not text:
            return [], []
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            return [], []
        names = rows[0]
        out: list[tuple] = []
        for raw in rows[1:]:
            # psql --csv prints a trailing "(N rows)" only in aligned mode, so
            # rows here are clean; empty strings mean NULL.
            out.append(tuple(_coerce(v) for v in raw))
        return names, out


def _coerce(value: str) -> Any:
    if value == "":
        return None
    low = value.lower()
    if low in {"t", "true"}:
        return True
    if low in {"f", "false"}:
        return False
    try:
        if "." in value or "e" in low:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _inline_params(sql: str, params: Sequence[Any]) -> str:
    """Substitute %s placeholders with literals. Test-only."""
    out = sql
    for value in params:
        out = out.replace("%s", _literal(value), 1)
    return out


def _literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_literal(v) for v in value)
        return f"ARRAY[{inner}]"
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def _shell_quote(text: str) -> str:
    return "'" + str(text).replace("'", "'\\''") + "'"

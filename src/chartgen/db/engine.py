"""Database connections and migrations.

psycopg is an optional extra, so every import of it is local to the function
that needs it. That keeps ``import chartgen.db.engine`` working on a machine
with no database driver, which matters because the router experiments and the
dataset tooling do not need one.

Two connection roles, and the distinction is enforced here rather than left to
the caller remembering: ``connect()`` is the ingestion/admin role, and
``connect_readonly()`` is the role the SQL specialist uses. Generated SQL only
ever reaches the second.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from chartgen.config import REPO_ROOT, Settings

MIGRATIONS = (
    "001_extensions.sql",
    "002_core.sql",
    "003_embeddings.sql",
    "004_views.sql",
    "005_roles.sql",
)

#: Migrations that need the pgvector extension. Skipped by `apply_migrations`
#: when `require_vector=False`, which is how the schema is tested against a
#: stock PostgreSQL server with no extensions available.
VECTOR_MIGRATIONS = frozenset({"001_extensions.sql", "003_embeddings.sql"})


def _require_psycopg():
    try:
        import psycopg

        return psycopg
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "database access needs the db extra: pip install -e '.[db]'"
        ) from exc


def connect(settings: Settings | None = None, autocommit: bool = False):
    """Connect as the read-write role. For ingestion and migrations."""
    psycopg = _require_psycopg()
    settings = settings or Settings.load()
    conn = psycopg.connect(settings.dsn(), autocommit=autocommit)
    _register_vector(conn)
    return conn


def connect_readonly(settings: Settings | None = None):
    """Connect as the SELECT-only role. The only connection generated SQL sees."""
    psycopg = _require_psycopg()
    settings = settings or Settings.load()
    return psycopg.connect(settings.dsn(read_only=True), autocommit=True)


def _register_vector(conn) -> None:
    """Teach psycopg the pgvector types, if both are present.

    Without this, inserting a list into a ``vector`` column fails with a type
    error, and reading one returns a string.
    """
    try:
        from pgvector.psycopg import register_vector

        register_vector(conn)
    except Exception:
        # pgvector not installed, or the extension is absent from this database.
        # Both are legitimate for the core-schema-only path.
        pass


@dataclass
class MigrationResult:
    applied: list[str]
    skipped: list[str]
    failed: str | None = None
    error: str = ""

    def ok(self) -> bool:
        return self.failed is None


def apply_migrations(
    settings: Settings | None = None,
    sql_dir: str | Path | None = None,
    require_vector: bool = True,
    psql_binary: str = "psql",
) -> MigrationResult:
    """Run the migrations in order with ``psql``.

    ``psql`` rather than psycopg because 005_roles.sql uses ``\\gexec`` and
    ``\\if``, which are psql meta-commands with no equivalent over the wire.
    Rewriting them as server-side DO blocks would mean giving up the
    idempotent-role pattern, so the migrations stay psql scripts and this
    function shells out.
    """
    settings = settings or Settings.load()
    sql_dir = Path(sql_dir) if sql_dir else REPO_ROOT / "sql"
    applied: list[str] = []
    skipped: list[str] = []

    env_password = settings.pg_password
    for name in MIGRATIONS:
        if name in VECTOR_MIGRATIONS and not require_vector:
            skipped.append(name)
            continue
        path = sql_dir / name
        if not path.is_file():
            return MigrationResult(applied, skipped, failed=name,
                                   error=f"missing migration file {path}")
        cmd = [
            psql_binary,
            "-h", settings.pg_host, "-p", str(settings.pg_port),
            "-U", settings.pg_user, "-d", settings.pg_db,
            "-v", "ON_ERROR_STOP=1",
            "-v", f"ro_user={settings.pg_ro_user}",
            "-v", f"ro_password={settings.pg_ro_password}",
            "-q", "-f", str(path),
        ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            env={**_clean_env(), "PGPASSWORD": env_password},
        )
        if proc.returncode != 0:
            return MigrationResult(
                applied, skipped, failed=name,
                error=(proc.stderr or proc.stdout).strip()[:2000],
            )
        applied.append(name)
    return MigrationResult(applied, skipped)


def _clean_env() -> dict[str, str]:
    import os

    return {k: v for k, v in os.environ.items() if k != "PGPASSWORD"}


def fetch_dicts(conn, sql: str, params: Sequence[Any] | None = None) -> list[dict[str, Any]]:
    """Run a query and return rows as dicts.

    Numerics come back as ``Decimal``, which is correct for money and wrong for
    JSON: ``json.dumps`` refuses it and Vega-Lite needs a number. Converted here,
    once, rather than at every call site.
    """
    from decimal import Decimal

    with conn.cursor() as cur:
        cur.execute(sql, params or ())
        if cur.description is None:
            return []
        names = [d[0] for d in cur.description]
        rows = cur.fetchall()

    out: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = {}
        for name, value in zip(names, row):
            if isinstance(value, Decimal):
                value = float(value)
            elif hasattr(value, "isoformat"):
                value = value.isoformat()
            record[name] = value
        out.append(record)
    return out


def health_check(settings: Settings | None = None) -> dict[str, Any]:
    """Is the database present, migrated, populated and dimensionally consistent?

    The embedding-dimension check exists because a mismatch between the column
    and the configured model is otherwise invisible: inserts fail much later, or
    worse, retrieval silently returns nonsense.
    """
    settings = settings or Settings.load()
    out: dict[str, Any] = {"ok": False, "checks": {}}
    try:
        conn = connect(settings)
    except Exception as exc:
        out["checks"]["connect"] = f"FAILED: {exc}"
        return out
    out["checks"]["connect"] = "ok"

    try:
        with conn.cursor() as cur:
            cur.execute("SELECT extname FROM pg_extension WHERE extname='vector'")
            out["checks"]["pgvector"] = "ok" if cur.fetchone() else "MISSING"

            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema='public' ORDER BY table_name"
            )
            present = {r[0] for r in cur.fetchall()}
            expected = {"companies", "filings", "facts", "metric_map",
                        "documents", "chunks", "v_annual_metrics", "v_chunks",
                        "v_facts_latest", "v_coverage"}
            missing = sorted(expected - present)
            out["checks"]["schema"] = "ok" if not missing else f"MISSING: {missing}"

            cur.execute(
                "SELECT a.atttypmod FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "WHERE c.relname='chunks' AND a.attname='embedding'"
            )
            row = cur.fetchone()
            if row is None:
                out["checks"]["embedding_dim"] = "column absent (003 not applied)"
            else:
                actual = int(row[0])
                out["checks"]["embedding_dim"] = (
                    "ok" if actual == settings.embed_dim
                    else (
                        f"MISMATCH: column is vector({actual}) but "
                        f"CHARTGEN_EMBED_DIM={settings.embed_dim}. Retrieval would "
                        f"fail or return nonsense."
                    )
                )

            counts: dict[str, int] = {}
            for table in ("companies", "filings", "facts", "documents", "chunks", "metric_map"):
                if table in present:
                    cur.execute(f"SELECT count(*) FROM {table}")
                    counts[table] = int(cur.fetchone()[0])
            out["counts"] = counts

            if "chunks" in present and counts.get("chunks"):
                cur.execute("SELECT count(*) FROM chunks WHERE embedding IS NULL")
                unembedded = int(cur.fetchone()[0])
                out["checks"]["embeddings_present"] = (
                    "ok" if unembedded == 0
                    else f"{unembedded} of {counts['chunks']} chunks have no embedding"
                )
    finally:
        conn.close()

    out["ok"] = all(str(v) == "ok" for v in out["checks"].values())
    return out

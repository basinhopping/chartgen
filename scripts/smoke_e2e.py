#!/usr/bin/env python
"""End-to-end smoke test against REAL SEC data.

Why this exists
---------------
Every stage downstream of the router -- EDGAR, XBRL, section extraction,
chunking, Postgres, the SQL specialist, the retrieval specialist, chart spec,
narration -- has only ever run against fixtures. Each one is individually
plausible and collectively unverified. Debugging that by hand means a dozen
round trips, each of which only tells you about one stage.

So this runs the whole path in order, keeps going past failures, and prints one
table saying which stages work. A single command produces a map rather than a
verdict, which is what you want when nothing is known to work yet.

Design notes
------------
* **No GPU required by default.** Embeddings use the hash stand-in and
  generation uses the stub backend, so this runs while the GPUs are busy.
  ``--real-embeddings`` and ``--real-llm`` opt into the heavy paths.
* **Failures do not stop the run.** A stage that cannot run because an earlier
  one failed is reported SKIP with the reason, so the table distinguishes
  "broken" from "never reached".
* **Reads are separated from writes.** Stages 2-5 hit EDGAR and parse without
  touching the database, so a schema problem does not hide a parsing problem.
* **Section extraction is instrumented, not trusted.** Stage 5 enumerates every
  candidate span and counts how many distinct Item headings fall inside the one
  chosen. A span containing many different items means the table of contents was
  captured instead of the section, which is the failure mode this pipeline is
  most exposed to and the one that is silent. See ``ingest/sections.py``.

The JSON report goes to artifacts/smoke/ so runs are comparable over time.
"""

from __future__ import annotations

import argparse
import json

import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _pin_gpu(argv: list[str]) -> None:
    """Set CUDA_VISIBLE_DEVICES before torch is imported anywhere.

    ``config.resolve_device`` deliberately refuses to choose among several
    visible GPUs, so --real-embeddings fails outright on a four-GPU node unless
    one is pinned. torch also snapshots the variable at import, which is why
    this reads raw argv instead of waiting for argparse.
    """
    import os

    for i, token in enumerate(argv):
        if token == "--gpu" and i + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
            return
        if token.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = token.split("=", 1)[1]
            return


_pin_gpu(sys.argv[1:])

PASS, FAIL, SKIP, WARN = "PASS", "FAIL", "SKIP", "WARN"


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------
@dataclass
class Result:
    name: str
    status: str
    seconds: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    remedy: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "seconds": round(self.seconds, 2),
            "message": self.message,
            "remedy": self.remedy,
            "detail": self.detail,
        }


@dataclass
class Ctx:
    """State threaded through the stages."""

    args: argparse.Namespace
    settings: Any = None
    client: Any = None
    conn: Any = None
    ticker: str = "AAPL"
    cik: str | None = None
    filings: list[dict[str, Any]] = field(default_factory=list)
    facts_payload: Any = None
    filing_html: bytes | None = None
    results: list[Result] = field(default_factory=list)

    def status_of(self, name: str) -> str | None:
        for r in self.results:
            if r.name == name:
                return r.status
        return None

    def passed(self, *names: str) -> bool:
        return all(self.status_of(n) == PASS for n in names)


class Skip(Exception):
    """Raised by a stage that cannot run. Reported as SKIP, not FAIL."""


class Stage:
    def __init__(self, name: str, fn: Callable[[Ctx], dict[str, Any] | None], blurb: str):
        self.name = name
        self.fn = fn
        self.blurb = blurb


def run_stage(stage: Stage, ctx: Ctx) -> Result:
    started = time.perf_counter()
    print(f"\n[{stage.name}] {stage.blurb}", flush=True)
    try:
        detail = stage.fn(ctx) or {}
    except Skip as exc:
        res = Result(stage.name, SKIP, time.perf_counter() - started, message=str(exc))
        print(f"  SKIP  {exc}", flush=True)
    except Exception as exc:
        res = Result(
            stage.name,
            FAIL,
            time.perf_counter() - started,
            message=f"{type(exc).__name__}: {exc}",
            detail={"traceback": traceback.format_exc()[-2500:]},
            remedy=REMEDIES.get(stage.name, ""),
        )
        print(f"  FAIL  {type(exc).__name__}: {exc}", flush=True)
        if ctx.args.traceback:
            print(traceback.format_exc(), flush=True)
    else:
        status = str(detail.pop("__status__", PASS))
        remedy = str(detail.pop("__remedy__", "") or REMEDIES.get(stage.name, ""))
        message = str(detail.pop("__message__", ""))
        res = Result(stage.name, status, time.perf_counter() - started,
                     detail=detail, message=message, remedy=remedy)
        marker = {PASS: "ok  ", WARN: "WARN", FAIL: "FAIL"}.get(status, status)
        print(f"  {marker}  {message or 'ok'}", flush=True)
        for key, value in detail.items():
            rendered = json.dumps(value, default=str)
            if len(rendered) > 300:
                rendered = rendered[:300] + " ..."
            print(f"        {key}: {rendered}", flush=True)
    ctx.results.append(res)
    return res


REMEDIES: dict[str, str] = {
    "config": "Copy .env.example to .env and set CHARTGEN_SEC_USER_AGENT to 'Name email'.",
    "db-connect": "Start Postgres (make db-up) then apply migrations (make db-migrate).",
    "db-schema": "Run: python -m chartgen.cli db-migrate",
    "edgar-tickers": "SEC returns 403 without an identifying User-Agent. Check CHARTGEN_SEC_USER_AGENT in .env.",
    "edgar-submissions": "Check the ticker exists in company_tickers.json and the network reaches data.sec.gov.",
    "xbrl-facts": "A filer with no XBRL companyfacts returns 404. Try a different ticker.",
    "sections": "Section extraction is heuristic. Read the candidate diagnostics in the JSON report.",
    "db-ingest": "Run the stages above first; this one needs both EDGAR and the database.",
    "schema-card": "The schema card reads live tables. Needs db-schema to pass.",
    "sql-specialist": "Check the generated SQL in the detail block against sql/004_views.sql.",
    "retrieval": "Needs chunks with embeddings. Re-run with --real-embeddings, or check stage db-ingest.",
    "pipeline": "Run with --traceback for the full stack.",
}


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def stage_config(ctx: Ctx) -> dict[str, Any]:
    from chartgen.config import Settings

    ctx.settings = Settings.load()
    s = ctx.settings
    out: dict[str, Any] = {
        "pg": f"{s.pg_user}@{s.pg_host}:{s.pg_port}/{s.pg_db}",
        "embed_model": s.embed_model,
        "embed_dim": s.embed_dim,
        "llm_backend": s.llm_backend,
        "sec_rate_limit": s.sec_rate_limit,
    }
    try:
        ua = s.require_sec_user_agent()
    except Exception as exc:
        out["__status__"] = FAIL
        out["__message__"] = str(exc)
        return out
    # Do not print the full contact address into logs that may be shared.
    name_part = ua.split("@")[0].strip()
    out["sec_user_agent"] = f"{name_part}@... ({len(ua)} chars)"
    out["__message__"] = "settings loaded, SEC User-Agent present"
    return out


def stage_db_connect(ctx: Ctx) -> dict[str, Any]:
    from chartgen.db.engine import connect

    ctx.conn = connect(ctx.settings)
    with ctx.conn.cursor() as cur:
        cur.execute("SELECT version()")
        version = cur.fetchone()[0]
    return {"server": version.split(" on ")[0], "__message__": "connected"}


def stage_db_schema(ctx: Ctx) -> dict[str, Any]:
    from chartgen.db.engine import health_check

    if ctx.conn is None:
        raise Skip("no database connection")
    report = health_check(ctx.settings)
    checks = report.get("checks", {})
    counts = report.get("counts", {})
    bad = {k: v for k, v in checks.items()
           if str(v) != "ok" and k != "embeddings_present"}
    out: dict[str, Any] = {"checks": checks, "counts": counts}
    if bad:
        out["__status__"] = FAIL
        out["__message__"] = f"schema not ready: {bad}"
    else:
        out["__message__"] = "schema present and dimensionally consistent"
    return out


def stage_edgar_tickers(ctx: Ctx) -> dict[str, Any]:
    from chartgen.ingest.edgar import EdgarClient

    s = ctx.settings
    ctx.client = EdgarClient(
        user_agent=s.require_sec_user_agent(),
        rate_limit=s.sec_rate_limit,
        timeout=s.sec_timeout,
        max_retries=s.sec_max_retries,
    )
    mapping = ctx.client.company_tickers()
    ctx.cik = mapping.get(ctx.ticker)
    if ctx.cik is None:
        return {"__status__": FAIL, "n_tickers": len(mapping),
                "__message__": f"{ctx.ticker} not found in company_tickers.json"}
    return {
        "n_tickers": len(mapping),
        "cik": ctx.cik,
        "__message__": f"{ctx.ticker} -> CIK {ctx.cik}",
    }


def stage_edgar_submissions(ctx: Ctx) -> dict[str, Any]:
    from chartgen.ingest.edgar import all_filings, recent_filings, submission_shards

    if ctx.client is None or ctx.cik is None:
        raise Skip("EDGAR client not available")
    payload = ctx.client.submissions(ctx.cik)
    # Report both, because the difference is the point: `recent` is capped and
    # `all_filings` reads shards only when it has to.
    from_recent = recent_filings(payload, "10-K", limit=ctx.args.years)
    filings = all_filings(ctx.client, payload, "10-K", limit=ctx.args.years)
    ctx.filings = filings
    sources: dict[str, int] = {}
    for f in filings:
        key = str(f.get("source") or "recent")
        sources[key] = sources.get(key, 0) + 1

    out: dict[str, Any] = {
        "name": payload.get("name"),
        "sic": payload.get("sicDescription"),
        "n_10k": len(filings),
        "n_10k_in_recent_only": len(from_recent),
        "shards_available": len(submission_shards(payload)),
        "sources": sources,
        "report_dates": [f["report_date"] for f in filings],
    }
    if filings and filings[0].get("shard_errors"):
        out["shard_errors"] = filings[0]["shard_errors"]
    if not filings:
        out["__status__"] = FAIL
        out["__message__"] = "no 10-K filings found in recent or any shard"
        return out
    if len(filings) < ctx.args.years:
        out["__status__"] = WARN
        out["__message__"] = (
            f"only {len(filings)} 10-Ks available, asked for {ctx.args.years}, "
            f"after reading {len(sources) - 1} shard(s)"
        )
    elif len(from_recent) < len(filings):
        out["__message__"] = (
            f"{len(filings)} 10-K filings; {len(filings) - len(from_recent)} came "
            f"from shards that .recent does not hold"
        )
    else:
        out["__message__"] = f"{len(filings)} 10-K filings, all from .recent"
    return out


def stage_xbrl_facts(ctx: Ctx) -> dict[str, Any]:
    from chartgen.ingest.xbrl import DEFAULT_CONCEPTS, iter_facts

    if ctx.client is None or ctx.cik is None:
        raise Skip("EDGAR client not available")
    ctx.facts_payload = ctx.client.company_facts(ctx.cik)
    facts = list(iter_facts(ctx.facts_payload, concepts=DEFAULT_CONCEPTS))
    known = {f["accession"] for f in ctx.filings}
    kept = [f for f in facts if f.accession in known or f.accession is None]

    by_concept: dict[str, int] = {}
    for f in kept:
        by_concept[f.concept] = by_concept.get(f.concept, 0) + 1
    years = sorted({f.fiscal_year for f in kept if f.fiscal_year})

    out: dict[str, Any] = {
        "facts_parsed": len(facts),
        "facts_kept_for_our_filings": len(kept),
        "distinct_concepts": len(by_concept),
        "fiscal_years": years,
        "top_concepts": dict(sorted(by_concept.items(), key=lambda kv: -kv[1])[:8]),
    }
    if not kept:
        out["__status__"] = FAIL
        out["__message__"] = (
            f"parsed {len(facts)} facts but none belong to the "
            f"{len(known)} filings we recorded -- the accession filter dropped everything"
        )
        return out
    if len(by_concept) < 3:
        out["__status__"] = WARN
        out["__message__"] = f"only {len(by_concept)} distinct concepts survived the filter"
        return out
    out["__message__"] = f"{len(kept)} facts across {len(by_concept)} concepts, FY {years[:1]}-{years[-1:]}"
    return out


def stage_sections(ctx: Ctx) -> dict[str, Any]:
    """Extract sections and report which selection rule the extractor needed.

    The silent failure here is capturing the table of contents instead of the
    section body, which ``sections.py`` now guards against by preferring the
    longest span that contains no foreign item heading. This stage reports the
    candidate span distribution and the rule that fired, so a filing that needed
    ``longest_span_fallback`` is visible on real data rather than assumed absent.
    """
    from chartgen.ingest.sections import (
        MIN_SECTION_CHARS,
        SECTION_SPECS,
        _item_pattern,
        extract_sections,
        foreign_items_in,
        html_to_text,
    )

    if ctx.client is None or not ctx.filings:
        raise Skip("no filing list")
    filing = ctx.filings[0]
    if not filing.get("primary_document"):
        return {"__status__": FAIL, "__message__": "filing has no primary document"}

    ctx.filing_html = ctx.client.filing_document(
        ctx.cik, filing["accession"], filing["primary_document"]
    )
    raw_bytes = len(ctx.filing_html)
    text = html_to_text(ctx.filing_html)
    extracted = extract_sections(ctx.filing_html)

    diagnostics: dict[str, Any] = {}
    suspicious: list[str] = []
    for key, spec in SECTION_SPECS.items():
        starts = sorted(
            m.end() for item in spec["start"] for m in _item_pattern(item).finditer(text)
        )
        ends = sorted(
            m.start() for item in spec["end"] for m in _item_pattern(item).finditer(text)
        )
        spans: list[int] = []
        for start in starts:
            after = [e for e in ends if e > start]
            spans.append((min(after) if after else len(text)) - start)

        entry: dict[str, Any] = {
            "n_start_candidates": len(starts),
            "n_end_candidates": len(ends),
            "candidate_span_chars": sorted(spans, reverse=True)[:6],
        }
        section = extracted["sections"].get(key)
        if section is not None:
            body = section.text
            # What the extractor settled on, plus what the *naive* longest-span
            # rule would have taken. When those differ, the contents-page trap
            # was present in this filing and the guard earned its place.
            naive_chars = max(spans) if spans else 0
            # Compare span against span. section.char_len is the *stripped*
            # text, so comparing it to a raw span length reports a difference
            # whenever the section merely began with whitespace.
            chosen_span = section.end_offset - section.start_offset
            entry.update(
                chars=section.char_len,
                chosen_span_chars=chosen_span,
                method=section.method,
                foreign_items_inside=section.foreign_items,
                naive_longest_span_chars=naive_chars,
                guard_changed_the_answer=naive_chars > chosen_span,
                head=body[:160].replace("\n", " "),
            )
            if section.method == "longest_span_fallback":
                suspicious.append(key)
                entry["verdict"] = (
                    f"SUSPECT: every candidate span crossed into another item "
                    f"({section.foreign_items[:6]}); extraction is not trustworthy here"
                )
            elif naive_chars > chosen_span:
                entry["verdict"] = (
                    f"clean span chosen; the naive longest-span rule would have "
                    f"taken {naive_chars - chosen_span} extra chars of another section"
                )
            else:
                entry["verdict"] = "clean span, and it was also the longest"
            # Belt and braces: the guard reads headings, so confirm the stored
            # text really is free of foreign headings.
            residual = foreign_items_in(body, spec["start"])
            if residual and section.method == "longest_clean_span":
                entry["verdict"] = f"INCONSISTENT: clean span still contains items {residual}"
                suspicious.append(key)
        else:
            entry["miss_reason"] = extracted["misses"].get(key)
            entry["verdict"] = "not extracted"
        diagnostics[key] = entry

    out: dict[str, Any] = {
        "accession": filing["accession"],
        "primary_document": filing["primary_document"],
        "raw_bytes": raw_bytes,
        # Which flattener ran. regex_fallback means degraded text: no entity
        # decoding and no block-boundary treatment.
        "parser": extracted.get("parser"),
        "parser_error": extracted.get("parser_error"),
        "flattened_chars": len(text),
        "min_section_chars": MIN_SECTION_CHARS,
        "extracted": sorted(extracted["sections"]),
        "missed": sorted(extracted["misses"]),
        "diagnostics": diagnostics,
    }
    if extracted.get("parser") == "regex_fallback":
        suspicious.append("parser")
    if not extracted["sections"]:
        out["__status__"] = FAIL
        out["__message__"] = f"no sections extracted: {extracted['misses']}"
    elif extracted.get("parser") == "regex_fallback":
        out["__status__"] = WARN
        out["__message__"] = (
            f"lxml did not run; text came from the regex fallback "
            f"({extracted.get('parser_error')}). Entities are undecoded and "
            f"block boundaries are approximate."
        )
    elif suspicious:
        out["__status__"] = WARN
        out["__message__"] = (
            f"extracted {sorted(extracted['sections'])} but {suspicious} look like "
            f"table-of-contents captures -- see diagnostics"
        )
    elif extracted["misses"]:
        out["__status__"] = WARN
        out["__message__"] = (
            f"extracted {sorted(extracted['sections'])}, missed {sorted(extracted['misses'])}"
        )
    else:
        out["__message__"] = f"extracted {sorted(extracted['sections'])}, spans look plausible"
    return out


def stage_db_ingest(ctx: Ctx) -> dict[str, Any]:
    from chartgen.ingest.load import ingest

    if ctx.conn is None:
        raise Skip("no database connection")
    if ctx.client is None:
        raise Skip("no EDGAR client")

    report = ingest(
        tickers=[ctx.ticker],
        years=ctx.args.years,
        settings=ctx.settings,
        skip_embeddings=not ctx.args.real_embeddings,
        limit_filings=ctx.args.limit_filings,
        client=ctx.client,
        conn=ctx.conn,
    )
    ctx.conn.commit()

    with ctx.conn.cursor() as cur:
        counts = {}
        for table in ("companies", "filings", "facts", "documents", "chunks"):
            cur.execute(f"SELECT count(*) FROM {table}")
            counts[table] = int(cur.fetchone()[0])
        cur.execute("SELECT count(*) FROM chunks WHERE embedding IS NOT NULL")
        counts["chunks_embedded"] = int(cur.fetchone()[0])

    out: dict[str, Any] = {
        "report": {k: v for k, v in report.items() if k != "errors"},
        "errors": report.get("errors", [])[:6],
        "table_counts": counts,
    }
    if report.get("n_errors"):
        out["__status__"] = WARN
        out["__message__"] = f"ingest completed with {report['n_errors']} error(s)"
    elif counts["facts"] == 0 and counts["chunks"] == 0:
        out["__status__"] = FAIL
        out["__message__"] = "ingest wrote no facts and no chunks"
    else:
        out["__message__"] = (
            f"{counts['facts']} facts, {counts['chunks']} chunks "
            f"({counts['chunks_embedded']} embedded)"
        )
    return out


def stage_schema_card(ctx: Ctx) -> dict[str, Any]:
    from chartgen.db.schema_card import from_connection
    from chartgen.db.engine import connect_readonly

    if ctx.conn is None:
        raise Skip("no database connection")
    # Deliberately through the read-only role: if that role is missing or
    # unprivileged, the SQL specialist is dead and this is where it shows.
    conn = connect_readonly(ctx.settings)
    try:
        card = from_connection(conn)
    finally:
        conn.close()
    rendered = card.render() if hasattr(card, "render") else str(card)
    return {
        "chars": len(rendered),
        "mentions_views": [v for v in ("v_annual_metrics", "v_chunks", "v_facts_latest")
                           if v in rendered],
        "head": rendered[:400],
        "__message__": "schema card built through the read-only role",
    }


def _company_name(ticker: str) -> str:
    """Ticker to the company name the backends recognise.

    Derived from the stub backend's own lookup table rather than a second copy,
    so the default questions take the same path a user's phrasing would. Asking
    about "AAPL" works only through a fallback regex; asking about "Apple"
    exercises the branch that actually matters.
    """
    try:
        from chartgen.llm.backend import _TICKERS

        for name, symbol in _TICKERS.items():
            if symbol == ticker.upper():
                return name.capitalize()
    except Exception:
        pass
    return ticker.upper()


def _numeric_question(ctx: Ctx) -> str:
    return ctx.args.numeric_question or (
        f"What was {_company_name(ctx.ticker)} revenue by fiscal year?"
    )


def _textual_question(ctx: Ctx) -> str:
    return ctx.args.textual_question or (
        f"What supply chain risks does {_company_name(ctx.ticker)} describe?"
    )


def _hybrid_question(ctx: Ctx) -> str:
    """Needs both specialists, which is the only question that tests the join."""
    name = _company_name(ctx.ticker)
    return (
        f"How did {name} revenue change over these years, and what risks "
        f"does the filing describe to that growth?"
    )


def _backend(ctx: Ctx):
    from chartgen.llm.backend import StubBackend, from_settings

    if not ctx.args.real_llm:
        return StubBackend()
    return from_settings(ctx.settings)


def stage_sql_specialist(ctx: Ctx) -> dict[str, Any]:
    from chartgen.db.engine import connect_readonly
    from chartgen.db.schema_card import from_connection, static_card
    from chartgen.specialists.sql_specialist import SqlSpecialist

    if ctx.conn is None:
        raise Skip("no database connection")

    def connect():
        return connect_readonly(ctx.settings)

    try:
        card = from_connection(connect())
    except Exception:
        card = static_card()

    specialist = SqlSpecialist(
        backend=_backend(ctx), card=card, connect=connect,
        row_limit=ctx.settings.sql_row_limit,
    )
    question = _numeric_question(ctx)
    result = specialist.run(question)
    out: dict[str, Any] = {
        "question": question,
        "ok": result.ok,
        "attempts": len(result.attempts),
        "row_count": result.row_count,
        "sql": result.sql,
        "error": result.error,
        "rows_head": result.rows[:5],
    }
    if not result.ok:
        out["__status__"] = FAIL
        out["__message__"] = f"specialist failed: {result.error}"
    elif result.row_count == 0:
        out["__status__"] = WARN
        out["__message__"] = "SQL ran but returned no rows"
    else:
        out["__message__"] = f"{result.row_count} rows from real filings"
    return out


def stage_retrieval(ctx: Ctx) -> dict[str, Any]:
    from chartgen.db.engine import connect_readonly
    from chartgen.ingest.embed import build_embedder
    from chartgen.specialists.retrieval_specialist import RetrievalSpecialist

    if ctx.conn is None:
        raise Skip("no database connection")
    with ctx.conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks WHERE embedding IS NOT NULL")
        embedded = int(cur.fetchone()[0])
    if embedded == 0:
        raise Skip(
            "no embedded chunks; retrieval is vector search. "
            "Re-run with --real-embeddings"
        )

    def connect():
        return connect_readonly(ctx.settings)

    if ctx.args.real_embeddings:
        embedder = build_embedder(
            "bge", model_name=ctx.settings.embed_model,
            device=ctx.settings.resolve_device(),
            max_length=ctx.settings.embed_max_tokens,
        )
    else:
        embedder = build_embedder("hash", dim=ctx.settings.embed_dim)

    specialist = RetrievalSpecialist(
        embedder=embedder, connect=connect, top_k=ctx.settings.retrieval_top_k
    )
    try:
        tickers = specialist.load_tickers()
    except Exception as exc:
        tickers = set()
        print(f"        (load_tickers failed: {exc})", flush=True)

    question = _textual_question(ctx)
    result = specialist.run(question)
    out: dict[str, Any] = {
        "question": question,
        "ok": result.ok,
        "n_passages": len(result.passages),
        "filters": result.filters,
        "under_returned": result.under_returned,
        "error": result.error,
        "known_tickers": len(tickers),
        "top_passage": (
            result.passages[0].content[:240].replace("\n", " ")
            if result.passages else None
        ),
    }
    if not result.ok:
        out["__status__"] = FAIL
        out["__message__"] = f"retrieval failed: {result.error}"
    elif not result.passages:
        out["__status__"] = WARN
        out["__message__"] = "retrieval ran but returned no passages"
    else:
        out["__message__"] = f"{len(result.passages)} passages retrieved"
    return out


def stage_pipeline(ctx: Ctx) -> dict[str, Any]:
    """The whole compound system on one real question.

    Imports ``_build_pipeline`` from the CLI rather than reconstructing it, so
    this exercises the same wiring the demo uses instead of a parallel copy that
    can drift.
    """
    from chartgen.cli import _build_pipeline

    if ctx.conn is None:
        raise Skip("no database connection")
    # The embedder must match whatever embedded the chunks, independently of
    # whether generation is stubbed. Passing it explicitly is the whole point of
    # the parameter; letting it follow `offline` is what silently searches one
    # embedding space with another space's query vector.
    pipeline = _build_pipeline(
        ctx.settings,
        offline=not ctx.args.real_llm,
        embedder_kind="bge" if ctx.args.real_embeddings else "hash",
    )

    outcomes: list[dict[str, Any]] = []
    questions = [
        _numeric_question(ctx), _textual_question(ctx), _hybrid_question(ctx),
    ]
    for question in questions:
        answer = pipeline.answer(question)
        outcomes.append({
            "question": question,
            "route": answer.route,
            "confidence": round(answer.confidence, 3),
            "clarifying": answer.clarifying,
            "rows": len(answer.rows),
            "passages": len(answer.passages),
            "chart_mark": answer.chart.mark if answer.chart else None,
            "chart_warnings": answer.chart.warnings if answer.chart else [],
            "narration_grounded": (
                answer.narration.grounded if answer.narration else None
            ),
            "narration_head": (
                answer.narration.text[:200] if answer.narration else None
            ),
            "errors": answer.errors,
            "stages": [s.name for s in answer.trace.stages],
            "total_ms": round(answer.trace.to_dict()["total_ms"], 1),
        })

    produced = [o for o in outcomes if (o["rows"] or o["passages"]) and not o["clarifying"]]
    out: dict[str, Any] = {"outcomes": outcomes}
    if not produced:
        out["__status__"] = FAIL
        out["__message__"] = "no question produced rows or passages"
    elif len(produced) < len(outcomes):
        out["__status__"] = WARN
        out["__message__"] = f"{len(produced)}/{len(outcomes)} questions produced evidence"
    else:
        out["__message__"] = f"all {len(outcomes)} questions produced evidence end to end"
    return out


STAGES: list[Stage] = [
    Stage("config", stage_config, "settings load and SEC User-Agent"),
    Stage("db-connect", stage_db_connect, "Postgres reachable"),
    Stage("db-schema", stage_db_schema, "migrations applied, embedding dim consistent"),
    Stage("edgar-tickers", stage_edgar_tickers, "SEC reachable, ticker resolves to CIK"),
    Stage("edgar-submissions", stage_edgar_submissions, "10-K filing list"),
    Stage("xbrl-facts", stage_xbrl_facts, "companyfacts parses into facts"),
    Stage("sections", stage_sections, "Item 1A / Item 7 extraction, instrumented"),
    Stage("db-ingest", stage_db_ingest, "write the filing to Postgres"),
    Stage("schema-card", stage_schema_card, "schema card via the read-only role"),
    Stage("sql-specialist", stage_sql_specialist, "numeric question against real facts"),
    Stage("retrieval", stage_retrieval, "textual question against real chunks"),
    Stage("pipeline", stage_pipeline, "full compound pipeline, both routes"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ticker", default="AAPL", help="single filer to smoke test")
    ap.add_argument("--years", type=int, default=3,
                    help="how many 10-K filings to ask for")
    ap.add_argument("--limit-filings", type=int, default=1,
                    help="cap filings actually written; 1 keeps the first run fast")
    ap.add_argument("--real-embeddings", action="store_true",
                    help="use bge instead of the hash stand-in (needs weights, prefers a GPU)")
    ap.add_argument("--real-llm", action="store_true",
                    help="use the configured generation backend instead of the stub")
    ap.add_argument("--only", default="",
                    help="comma-separated stage names to run")
    ap.add_argument("--up-to", default="",
                    help="run stages through this one, inclusive")
    ap.add_argument("--numeric-question", default="")
    ap.add_argument("--textual-question", default="")
    ap.add_argument("--gpu", default=None,
                    help="CUDA device index, applied before torch is imported; "
                         "required with --real-embeddings on a multi-GPU box")
    ap.add_argument("--traceback", action="store_true", help="print full stacks")
    ap.add_argument("--out", default="",
                    help="JSON report path (default artifacts/smoke/<stamp>.json)")
    args = ap.parse_args(argv)

    ctx = Ctx(args=args, ticker=args.ticker.strip().upper())

    selected = STAGES
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = wanted - {s.name for s in STAGES}
        if unknown:
            print(f"unknown stage(s): {sorted(unknown)}")
            print(f"known: {[s.name for s in STAGES]}")
            return 2
        selected = [s for s in STAGES if s.name in wanted]
    elif args.up_to:
        names = [s.name for s in STAGES]
        if args.up_to not in names:
            print(f"unknown stage {args.up_to!r}; known: {names}")
            return 2
        selected = STAGES[: names.index(args.up_to) + 1]

    print("=" * 74)
    print(f"chartgen end-to-end smoke test   ticker={ctx.ticker}  "
          f"embeddings={'bge' if args.real_embeddings else 'hash'}  "
          f"llm={'real' if args.real_llm else 'stub'}")
    print("=" * 74)

    started = time.time()
    for stage in selected:
        run_stage(stage, ctx)

    if ctx.conn is not None:
        try:
            ctx.conn.close()
        except Exception:
            pass

    # ------------------------------------------------------------- summary
    width = max(len(r.name) for r in ctx.results)
    print("\n" + "=" * 74)
    print("SUMMARY")
    print("=" * 74)
    for r in ctx.results:
        print(f"  {r.status:<4}  {r.name:<{width}}  {r.seconds:6.2f}s  {r.message}")

    tally: dict[str, int] = {}
    for r in ctx.results:
        tally[r.status] = tally.get(r.status, 0) + 1
    print("\n  " + "  ".join(f"{k}={v}" for k, v in sorted(tally.items())))
    print(f"  elapsed {time.time() - started:.1f}s")

    failures = [r for r in ctx.results if r.status == FAIL]
    if failures:
        print("\nFIRST FAILURE")
        first = failures[0]
        print(f"  stage   {first.name}")
        print(f"  message {first.message}")
        if first.remedy:
            print(f"  try     {first.remedy}")

    out_path = Path(args.out) if args.out else (
        REPO / "artifacts" / "smoke" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "started_at": started,
                "ticker": ctx.ticker,
                "args": vars(args),
                "tally": tally,
                "results": [r.to_dict() for r in ctx.results],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nreport  {out_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

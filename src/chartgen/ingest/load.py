"""The ingestion run: EDGAR to Postgres.

Order matters, and each step is resumable because the whole thing is slow and
network-bound:

    tickers -> CIKs -> submissions -> 10-K list
                                   -> companyfacts -> facts        (numeric)
                                   -> filing HTML  -> sections
                                                   -> chunks
                                                   -> embeddings   (text)

Everything writes with ``ON CONFLICT DO NOTHING`` or an explicit upsert, so a
re-run after a failure costs API calls but never duplicates rows. That is what
the ``facts_natural_key`` constraint and the ``documents``/``chunks`` unique
constraints are for.

The report is the deliverable as much as the data is. A silent ingest that
"worked" but extracted Item 1A from 3 of 40 filings is the failure mode here, and
it is invisible unless hit rates are counted and printed. So the report carries
per-section hit rates, miss reasons, fact counts by concept, and the EDGAR
client's own request statistics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from chartgen.config import Settings
from chartgen.ingest.chunking import ApproxTokenCounter, HFTokenCounter, chunk_text
from chartgen.ingest.edgar import (
    EdgarClient,
    SecError,
    SecNotFound,
    all_filings,
    pad_cik,
    recent_filings,
)
from chartgen.ingest.sections import extract_sections, section_report
from chartgen.ingest.xbrl import DEFAULT_CONCEPTS, iter_facts, metric_map_rows

#: Default corpus. Large-cap technology filers, chosen because they file
#: consistently, tag XBRL thoroughly, and have substantial Item 1A and Item 7
#: sections. Same-domain by design: see the project plan's reasoning about the
#: router learning topic vocabulary instead of question type.
DEFAULT_TICKERS: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO", "ORCL",
    "CRM", "AMD", "INTC", "CSCO", "ADBE", "QCOM", "TXN", "NFLX",
)


@dataclass
class IngestReport:
    started_at: float = field(default_factory=time.time)
    companies: int = 0
    filings: int = 0
    facts_inserted: int = 0
    documents: int = 0
    chunks: int = 0
    embeddings: int = 0
    errors: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    section_results: list[dict[str, Any]] = field(default_factory=list)
    edgar_stats: dict[str, Any] = field(default_factory=dict)
    #: Where each filer's history came from: "recent" only, or which shards.
    filing_sources: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        elapsed = time.time() - self.started_at
        return {
            "elapsed_seconds": round(elapsed, 1),
            "companies": self.companies,
            "filings": self.filings,
            "facts_inserted": self.facts_inserted,
            "documents": self.documents,
            "chunks": self.chunks,
            "embeddings": self.embeddings,
            "sections": section_report(self.section_results) if self.section_results else {},
            "filing_sources": dict(sorted(self.filing_sources.items())),
            "edgar": self.edgar_stats,
            "n_errors": len(self.errors),
            "errors": self.errors[:40],
            "skipped": self.skipped[:40],
        }


def ingest(
    tickers: Sequence[str] | None = None,
    years: int = 5,
    settings: Settings | None = None,
    *,
    skip_text: bool = False,
    skip_embeddings: bool = False,
    limit_filings: int | None = None,
    read_shards: bool = True,
    client: EdgarClient | None = None,
    conn: Any = None,
) -> dict[str, Any]:
    """Run an ingestion pass. Returns the report as a dict."""
    settings = settings or Settings.load()
    tickers = [t.strip().upper() for t in (tickers or DEFAULT_TICKERS) if t.strip()]
    report = IngestReport()

    client = client or EdgarClient(
        user_agent=settings.require_sec_user_agent(),
        rate_limit=settings.sec_rate_limit,
        timeout=settings.sec_timeout,
        max_retries=settings.sec_max_retries,
    )

    owns_conn = conn is None
    if conn is None:
        from chartgen.db.engine import connect

        conn = connect(settings)

    try:
        _seed_metric_map(conn)

        print("resolving tickers to CIKs ...", flush=True)
        try:
            ticker_map = client.company_tickers()
        except SecError as exc:
            report.errors.append(f"could not fetch company_tickers.json: {exc}")
            return report.to_dict()

        counter = None
        if not skip_text:
            try:
                counter = HFTokenCounter(settings.embed_model)
                counter.count("warmup")  # force the load now, not mid-corpus
            except Exception as exc:
                print(f"  exact tokenizer unavailable ({exc}); using the approximation")
                counter = ApproxTokenCounter()

        embedder = None
        if not skip_text and not skip_embeddings:
            from chartgen.ingest.embed import build_embedder

            try:
                embedder = build_embedder(
                    "bge", model_name=settings.embed_model,
                    device=settings.resolve_device(),
                    max_length=settings.embed_max_tokens,
                )
                embedder.dim  # force the load
            except Exception as exc:
                report.errors.append(f"embedder unavailable, chunks stored unembedded: {exc}")
                embedder = None

        for ticker in tickers:
            cik = ticker_map.get(ticker)
            if cik is None:
                report.skipped.append(f"{ticker}: not in company_tickers.json")
                continue
            try:
                _ingest_company(
                    client, conn, ticker, cik, years, report,
                    skip_text=skip_text, counter=counter, embedder=embedder,
                    limit_filings=limit_filings, settings=settings,
                    read_shards=read_shards,
                )
            except SecNotFound as exc:
                report.skipped.append(f"{ticker}: {exc}")
            except Exception as exc:
                report.errors.append(f"{ticker}: {type(exc).__name__}: {exc}")
            conn.commit()

        report.edgar_stats = dict(client.stats)
    finally:
        if owns_conn:
            try:
                conn.commit()
                conn.close()
            except Exception:
                pass

    return report.to_dict()


def _seed_metric_map(conn) -> None:
    rows = metric_map_rows()
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO metric_map (metric, taxonomy, concept, unit, priority) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            rows,
        )
    conn.commit()


def _ingest_company(
    client: EdgarClient,
    conn,
    ticker: str,
    cik: str,
    years: int,
    report: IngestReport,
    *,
    skip_text: bool,
    counter,
    embedder,
    limit_filings: int | None,
    settings: Settings,
    read_shards: bool = True,
) -> None:
    cik = pad_cik(cik)
    print(f"\n{ticker} (CIK {cik})", flush=True)

    submissions = client.submissions(cik)
    name = submissions.get("name") or ticker
    sic = str(submissions.get("sic") or "") or None
    sic_desc = submissions.get("sicDescription")

    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO companies (cik, ticker, name, sic, sic_description) "
            "VALUES (%s, %s, %s, %s, %s) "
            "ON CONFLICT (cik) DO UPDATE SET ticker = EXCLUDED.ticker, "
            "name = EXCLUDED.name, sic = EXCLUDED.sic, "
            "sic_description = EXCLUDED.sic_description",
            (cik, ticker, name, sic, sic_desc),
        )
    report.companies += 1

    # `filings.recent` is capped, so a prolific filer's older 10-Ks live in
    # additional shards. Apple's payload yields three here with one shard behind
    # it, which is why `--years 5` silently returned three years before this.
    # all_filings fetches a shard only when `recent` has not already satisfied
    # the limit, so the common case costs exactly what it did before.
    want = limit_filings or years
    if read_shards:
        filings = all_filings(client, submissions, "10-K", limit=want)
    else:
        filings = recent_filings(submissions, "10-K", limit=want)

    for filing in filings:
        source = str(filing.get("source") or "recent")
        report.filing_sources[source] = report.filing_sources.get(source, 0) + 1
        for message in filing.get("shard_errors") or []:
            report.errors.append(f"{ticker}: submissions shard: {message}")

    print(f"  {len(filings)} 10-K filings"
          + (f" (asked for {want})" if len(filings) < want else ""), flush=True)

    with conn.cursor() as cur:
        for filing in filings:
            fiscal_year = int((filing["report_date"] or "0")[:4] or 0) or None
            cur.execute(
                "INSERT INTO filings (accession, cik, form, fiscal_year, "
                "fiscal_period, period_end, filed_date, primary_doc_url) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (accession) DO NOTHING",
                (
                    filing["accession"], cik, filing["form"], fiscal_year, "FY",
                    filing["report_date"] or None, filing["filing_date"] or None,
                    _doc_url(cik, filing["accession"], filing["primary_document"]),
                ),
            )
            report.filings += 1

    # ------------------------------------------------------------ numeric
    try:
        payload = client.company_facts(cik)
    except SecNotFound:
        report.skipped.append(f"{ticker}: no XBRL companyfacts")
        payload = None

    if payload is not None:
        known = {f["accession"] for f in filings}
        facts = [
            f for f in iter_facts(payload, concepts=DEFAULT_CONCEPTS)
            # Only keep facts whose source filing is one we recorded, so the FK
            # holds and the corpus stays the set of filings we actually have.
            if f.accession in known or f.accession is None
        ]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO facts (cik, accession, taxonomy, concept, label, unit, "
                "period_start, period_end, is_instant, fiscal_year, fiscal_period, "
                "form, filed_date, value) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT DO NOTHING",
                [f.as_row() for f in facts],
            )
        report.facts_inserted += len(facts)
        print(f"  {len(facts)} numeric facts", flush=True)

    if skip_text:
        return

    # --------------------------------------------------------------- text
    for filing in filings:
        accession = filing["accession"]
        primary = filing["primary_document"]
        if not primary:
            report.skipped.append(f"{ticker} {accession}: no primary document")
            continue
        try:
            raw = client.filing_document(cik, accession, primary)
        except SecError as exc:
            report.errors.append(f"{ticker} {accession}: {exc}")
            continue

        extracted = extract_sections(raw)
        report.section_results.append(extracted)
        fiscal_year = int((filing["report_date"] or "0")[:4] or 0) or None

        for key, section in extracted["sections"].items():
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO documents (accession, cik, section, section_title, "
                    "fiscal_year, char_len) VALUES (%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT (accession, section) DO UPDATE SET "
                    "char_len = EXCLUDED.char_len RETURNING id",
                    (accession, cik, key, section.title, fiscal_year, section.char_len),
                )
                document_id = int(cur.fetchone()[0])
            report.documents += 1

            chunks = chunk_text(
                section.text,
                max_tokens=settings.embed_max_tokens,
                overlap_tokens=settings.chunk_overlap_tokens,
                counter=counter,
            )
            vectors = None
            if embedder is not None and chunks:
                try:
                    vectors = embedder.embed_passages([c.text for c in chunks])
                except Exception as exc:
                    report.errors.append(f"{ticker} {accession} {key}: embed failed: {exc}")

            with conn.cursor() as cur:
                for i, chunk in enumerate(chunks):
                    if vectors is not None:
                        cur.execute(
                            "INSERT INTO chunks (document_id, cik, accession, section, "
                            "fiscal_year, chunk_index, token_count, content, embedding) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                            "ON CONFLICT (document_id, chunk_index) DO UPDATE SET "
                            "content = EXCLUDED.content, embedding = EXCLUDED.embedding",
                            (document_id, cik, accession, key, fiscal_year,
                             chunk.index, chunk.token_count, chunk.text,
                             vectors[i].tolist()),
                        )
                        report.embeddings += 1
                    else:
                        cur.execute(
                            "INSERT INTO chunks (document_id, cik, accession, section, "
                            "fiscal_year, chunk_index, token_count, content) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                            "ON CONFLICT (document_id, chunk_index) DO UPDATE SET "
                            "content = EXCLUDED.content",
                            (document_id, cik, accession, key, fiscal_year,
                             chunk.index, chunk.token_count, chunk.text),
                        )
                    report.chunks += 1

        if extracted["misses"]:
            for key, reason in extracted["misses"].items():
                report.skipped.append(f"{ticker} {accession} {key}: {reason}")
        print(
            f"  {accession}: sections {sorted(extracted['sections'])}"
            f" misses {sorted(extracted['misses'])}",
            flush=True,
        )


def _doc_url(cik: str, accession: str, filename: str | None) -> str | None:
    if not filename:
        return None
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
        f"{accession.replace('-', '')}/{filename}"
    )

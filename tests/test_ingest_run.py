"""The ingestion run, end to end, with no network and no database.

``chartgen.ingest.load.ingest`` is the function that orchestrates everything:
tickers to CIKs, submissions to a 10-K list, companyfacts to fact rows, filing
HTML to sections to chunks, and all the SQL in between. Its pieces were tested
individually; the orchestration never was. That is the gap these tests close,
because orchestration bugs are the ones that look like success.

Two fakes stand in:

``FakeTransport``    serves the four EDGAR endpoints from fixtures, so the
                     client's own URL construction, JSON handling and the
                     column-oriented ``filings.recent`` unpacking are all
                     exercised for real. Only the socket is fake.
``RecordingConn``    a DB-API-shaped object that records every statement and
                     its parameters, and answers the one ``RETURNING id`` the
                     ingest depends on. Assertions then read what *would* have
                     been written, which is stricter than checking a row count.

The specific failure these guard against: the fact filter. Facts are kept only
when their source accession is one of the filings we recorded, so a mismatch
between the filing list and the accessions in companyfacts silently drops every
numeric row while the ingest still reports a clean run.
"""

from __future__ import annotations

import json

import pytest

from chartgen.config import Settings
from chartgen.ingest.edgar import EdgarClient
from chartgen.ingest.load import ingest

CIK = "0000320193"
ACC_2024 = "0000320193-24-000123"
ACC_2023 = "0000320193-23-000106"
#: A 10-Q accession. Present in companyfacts, absent from our 10-K list, and so
#: must not survive the filter.
ACC_10Q = "0000320193-24-000081"

RISK_PARA = (
    "Our business is subject to numerous risks. We depend on a small number of "
    "contract manufacturers concentrated in a single region, and a disruption "
    "to those relationships could materially harm our operating results. "
)
MDA_PARA = (
    "Total net sales increased, driven by higher Services revenue and offset in "
    "part by lower hardware unit volumes across certain segments. "
)


def _filing_html() -> bytes:
    def paras(text: str, n: int) -> str:
        return "\n".join(f"<p>{text}</p>" for _ in range(n))

    return (
        "<html><body>"
        "<table>"
        "<tr><td>Item 1.</td><td>Business</td><td>4</td></tr>"
        "<tr><td>Item 1A.</td><td>Risk Factors</td><td>12</td></tr>"
        "<tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>30</td></tr>"
        "<tr><td>Item 7.</td><td>Management's Discussion and Analysis</td><td>40</td></tr>"
        "<tr><td>Item 8.</td><td>Financial Statements</td><td>61</td></tr>"
        "</table>"
        "<p><b>Item 1. Business</b></p>"
        "<p>We design and market consumer electronics and services.</p>"
        "<p><b>Item 1A. Risk Factors</b></p>" + paras(RISK_PARA, 60) +
        "<p><b>Item 1B. Unresolved Staff Comments</b></p><p>None.</p>"
        "<p><b>Item 7. Management's Discussion and Analysis</b></p>" + paras(MDA_PARA, 50) +
        "<p><b>Item 8. Financial Statements</b></p><p>See the index.</p>"
        "</body></html>"
    ).encode()


def _companyfacts() -> dict:
    def usd(start, end, val, accn, fy, form="10-K", fp="FY"):
        return {"start": start, "end": end, "val": val, "accn": accn,
                "fy": fy, "fp": fp, "form": form, "filed": f"{fy}-11-01"}

    return {
        "cik": 320193,
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "label": "Revenue from Contract with Customer",
                    "units": {"USD": [
                        usd("2023-10-01", "2024-09-28", 391035000000, ACC_2024, 2024),
                        usd("2022-10-01", "2023-09-30", 383285000000, ACC_2024, 2024),
                        usd("2022-10-01", "2023-09-30", 383285000000, ACC_2023, 2023),
                        # A 10-Q fact: right concept, wrong form and wrong
                        # accession. Must be filtered twice over.
                        usd("2024-01-01", "2024-03-30", 90753000000, ACC_10Q, 2024,
                            form="10-Q", fp="Q2"),
                    ]},
                },
                "GrossProfit": {
                    "label": "Gross Profit",
                    "units": {"USD": [
                        usd("2023-10-01", "2024-09-28", 180683000000, ACC_2024, 2024),
                        usd("2022-10-01", "2023-09-30", 169148000000, ACC_2023, 2023),
                    ]},
                },
                "Assets": {
                    "label": "Assets",
                    # Instantaneous: no "start". Exercises is_instant.
                    "units": {"USD": [
                        {"end": "2024-09-28", "val": 364980000000, "accn": ACC_2024,
                         "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
                    ]},
                },
                # Not in DEFAULT_CONCEPTS; must not appear.
                "EntityCommonStockSharesOutstanding": {
                    "label": "Shares",
                    "units": {"shares": [
                        {"end": "2024-09-28", "val": 15116786000, "accn": ACC_2024,
                         "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
                    ]},
                },
            }
        },
    }


def _submissions() -> dict:
    return {
        "cik": 320193,
        "name": "Apple Inc.",
        "sic": "3571",
        "sicDescription": "Electronic Computers",
        "filings": {
            # Column-oriented, exactly as EDGAR serves it, and deliberately
            # out of order so the sort is exercised.
            "recent": {
                "accessionNumber": [ACC_10Q, ACC_2023, ACC_2024],
                "form": ["10-Q", "10-K", "10-K"],
                "filingDate": ["2024-05-02", "2023-11-03", "2024-11-01"],
                "reportDate": ["2024-03-30", "2023-09-30", "2024-09-28"],
                "primaryDocument": ["aapl-q2.htm", "aapl-20230930.htm", "aapl-20240928.htm"],
            },
            "files": [],
        },
    }


class FakeTransport:
    """Serves the EDGAR endpoints. Records every URL requested."""

    def __init__(self) -> None:
        self.urls: list[str] = []

    def fetch(self, url: str, headers: dict[str, str], timeout: float):
        self.urls.append(url)
        assert "User-Agent" in headers, "every SEC request must identify itself"
        if url.endswith("company_tickers.json"):
            body = json.dumps({
                "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
                "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
            }).encode()
        elif "/submissions/" in url:
            body = json.dumps(_submissions()).encode()
        elif "/companyfacts/" in url:
            body = json.dumps(_companyfacts()).encode()
        elif url.endswith(".htm"):
            body = _filing_html()
        else:
            return 404, b"not found", {}
        return 200, body, {"content-type": "application/json"}


class RecordingCursor:
    def __init__(self, log: list[tuple[str, tuple]]):
        self.log = log
        self._next_doc_id = 1
        self._pending_returning = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql: str, params=()):
        self.log.append((sql, tuple(params) if params else ()))
        self._pending_returning = "RETURNING id" in sql

    def executemany(self, sql: str, seq):
        for params in seq:
            self.log.append((sql, tuple(params)))
        self._pending_returning = False

    def fetchone(self):
        if self._pending_returning:
            doc_id = self._next_doc_id
            self._next_doc_id += 1
            return (doc_id,)
        return None

    def close(self):
        pass


class RecordingConn:
    def __init__(self) -> None:
        self.log: list[tuple[str, tuple]] = []
        self.commits = 0
        self._cursor = RecordingCursor(self.log)

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1

    def close(self):
        pass

    # ------------------------------------------------------------- helpers
    def rows_for(self, table: str) -> list[tuple]:
        """Parameters of every INSERT into one table."""
        needle = f"INSERT INTO {table} "
        return [params for sql, params in self.log if needle in sql]


@pytest.fixture()
def run():
    settings = Settings(sec_user_agent="Test Runner test@example.com")
    transport = FakeTransport()
    client = EdgarClient(user_agent=settings.sec_user_agent, transport=transport)
    conn = RecordingConn()
    report = ingest(
        tickers=["AAPL"], years=2, settings=settings,
        skip_embeddings=True, client=client, conn=conn,
    )
    return report, conn, transport


# ---------------------------------------------------------------------------
# the orchestration
# ---------------------------------------------------------------------------
def test_ingest_reports_no_errors(run):
    report, _, _ = run
    assert report["n_errors"] == 0, report["errors"]


def test_company_and_both_annual_filings_are_written(run):
    report, conn, _ = run
    assert report["companies"] == 1
    companies = conn.rows_for("companies")
    assert len(companies) == 1
    assert companies[0][0] == CIK
    assert companies[0][1] == "AAPL"
    assert companies[0][2] == "Apple Inc."

    filings = conn.rows_for("filings")
    accessions = [row[0] for row in filings]
    assert sorted(accessions) == sorted([ACC_2023, ACC_2024])
    assert ACC_10Q not in accessions, "a 10-Q must not be ingested as a filing"


def test_filings_are_ordered_most_recent_first(run):
    """``recent_filings`` sorts by report date descending.

    The fixture lists 2023 before 2024, so an unsorted implementation would
    truncate to the wrong filings once ``limit`` bites.
    """
    _, conn, _ = run
    years = [row[3] for row in conn.rows_for("filings")]
    assert years == [2024, 2023]


# ---------------------------------------------------------------------------
# the fact filter -- the silent one
# ---------------------------------------------------------------------------
def test_facts_survive_the_accession_filter(run):
    """Facts are kept only for accessions we recorded. Some must survive.

    Zero surviving facts is the failure mode worth a dedicated test: the ingest
    returns a clean report, the database has filings and chunks, and every
    numeric question answers with no rows.
    """
    report, conn, _ = run
    facts = conn.rows_for("facts")
    assert report["facts_inserted"] > 0
    assert len(facts) > 0

    accessions = {row[1] for row in facts}
    assert accessions <= {ACC_2023, ACC_2024}, f"foreign accessions leaked: {accessions}"
    assert ACC_10Q not in accessions


def test_restated_prior_year_lands_on_its_own_fiscal_year(run):
    """The FY2024 10-K restates FY2023 revenue; both must be present and distinct.

    ``fy`` in companyfacts is the *filing's* frame, so taking it directly would
    collapse three years of history onto one year with real-looking numbers.
    """
    _, conn, _ = run
    revenue = [
        row for row in conn.rows_for("facts")
        if row[3] == "RevenueFromContractWithCustomerExcludingAssessedTax"
    ]
    by_year = {row[9]: row[13] for row in revenue}
    assert 2024 in by_year and 2023 in by_year, by_year
    assert by_year[2024] == pytest.approx(391035000000.0)
    assert by_year[2023] == pytest.approx(383285000000.0)


def test_only_curated_concepts_are_stored(run):
    _, conn, _ = run
    concepts = {row[3] for row in conn.rows_for("facts")}
    assert "EntityCommonStockSharesOutstanding" not in concepts
    assert "RevenueFromContractWithCustomerExcludingAssessedTax" in concepts
    assert "GrossProfit" in concepts


def test_instantaneous_fact_is_flagged_and_has_no_start(run):
    _, conn, _ = run
    assets = [row for row in conn.rows_for("facts") if row[3] == "Assets"]
    assert assets, "the balance-sheet fact was dropped"
    row = assets[0]
    assert row[6] is None, "an instantaneous fact must have no period_start"
    assert row[8] is True, "is_instant must be set"


def test_metric_map_is_seeded(run):
    _, conn, _ = run
    rows = conn.rows_for("metric_map")
    assert len(rows) > 10
    assert any(row[0] == "revenue" for row in rows)


# ---------------------------------------------------------------------------
# the text path
# ---------------------------------------------------------------------------
def test_both_sections_are_extracted_from_every_filing(run):
    report, conn, _ = run
    documents = conn.rows_for("documents")
    assert len(documents) == 4, "two sections times two filings"
    sections = {row[2] for row in documents}
    assert sections == {"item1a", "item7"}

    hit = report["sections"]["sections"]
    assert hit["item1a"]["hit_rate"] == 1.0
    assert hit["item7"]["hit_rate"] == 1.0
    assert hit["item1a"]["methods"] == {"longest_clean_span": 2}


def test_chunks_are_written_with_their_document_id(run):
    report, conn, _ = run
    chunks = conn.rows_for("chunks")
    assert report["chunks"] == len(chunks) > 0
    document_ids = {row[0] for row in chunks}
    assert len(document_ids) == 4, "chunks must spread across all four documents"
    assert all(isinstance(i, int) and i > 0 for i in document_ids)


def test_chunk_contents_are_section_text_not_the_contents_page(run):
    _, conn, _ = run
    item1a_chunks = [row for row in conn.rows_for("chunks") if row[3] == "item1a"]
    assert item1a_chunks
    joined = " ".join(row[7] for row in item1a_chunks)
    assert "contract manufacturers" in joined
    assert "Unresolved Staff Comments" not in joined


def test_no_embeddings_when_skipped(run):
    report, conn, _ = run
    assert report["embeddings"] == 0
    for sql, _ in conn.log:
        if "INSERT INTO chunks" in sql:
            assert "embedding" not in sql


# ---------------------------------------------------------------------------
# the client's own behaviour under the orchestration
# ---------------------------------------------------------------------------
def test_each_endpoint_is_called_once_per_filing_and_no_more(run):
    """Guards against a refactor that re-fetches companyfacts per filing.

    companyfacts for a large filer is several megabytes, and the SEC rate limit
    is the binding constraint on a full ingest.
    """
    _, _, transport = run
    assert sum("company_tickers" in u for u in transport.urls) == 1
    assert sum("/submissions/" in u for u in transport.urls) == 1
    assert sum("/companyfacts/" in u for u in transport.urls) == 1
    assert sum(u.endswith(".htm") for u in transport.urls) == 2


def test_filing_documents_are_fetched_from_the_archives_path(run):
    _, _, transport = run
    docs = [u for u in transport.urls if u.endswith(".htm")]
    for url in docs:
        # CIK unpadded in the Archives path, accession stripped of dashes.
        assert "/Archives/edgar/data/320193/" in url
        assert "-" not in url.rsplit("/", 2)[-2]


def test_unknown_ticker_is_skipped_not_fatal():
    settings = Settings(sec_user_agent="Test Runner test@example.com")
    client = EdgarClient(user_agent=settings.sec_user_agent, transport=FakeTransport())
    conn = RecordingConn()
    report = ingest(
        tickers=["AAPL", "NOTATICKER"], years=2, settings=settings,
        skip_embeddings=True, client=client, conn=conn,
    )
    assert report["companies"] == 1
    assert any("NOTATICKER" in s for s in report["skipped"])
    assert report["n_errors"] == 0


def test_limit_filings_caps_the_text_work():
    settings = Settings(sec_user_agent="Test Runner test@example.com")
    transport = FakeTransport()
    client = EdgarClient(user_agent=settings.sec_user_agent, transport=transport)
    conn = RecordingConn()
    report = ingest(
        tickers=["AAPL"], years=5, settings=settings, skip_embeddings=True,
        limit_filings=1, client=client, conn=conn,
    )
    assert report["filings"] == 1
    assert sum(u.endswith(".htm") for u in transport.urls) == 1
    # And the facts filter must narrow with it, not keep the dropped filing's.
    accessions = {row[1] for row in conn.rows_for("facts")}
    assert accessions <= {ACC_2024}


def test_skip_text_leaves_facts_but_no_documents():
    settings = Settings(sec_user_agent="Test Runner test@example.com")
    transport = FakeTransport()
    client = EdgarClient(user_agent=settings.sec_user_agent, transport=transport)
    conn = RecordingConn()
    report = ingest(
        tickers=["AAPL"], years=2, settings=settings,
        skip_text=True, client=client, conn=conn,
    )
    assert report["facts_inserted"] > 0
    assert report["documents"] == 0
    assert report["chunks"] == 0
    assert not any(u.endswith(".htm") for u in transport.urls)

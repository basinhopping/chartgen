"""Older filings live in submissions shards, which the ingest never read.

``submissions.filings.recent`` is capped: roughly the last year or the last
thousand filings, whichever is larger. For a prolific filer that is only two or
three 10-Ks. Apple's payload returned **three** when the smoke test asked for
five, and reported ``older_filing_shards_not_read: 1`` -- the diagnostic noticed
it, nothing acted on it, and ``--years 5`` silently meant three years.

It did not bite immediately because each 10-K restates two prior fiscal years of
income-statement figures, so three filings still yielded six fiscal years of
*facts*. The gap is in the **text**: three filings means three years of Risk
Factors and MD&A, not five.

``all_filings`` reads shards only when ``recent`` has not already satisfied the
limit, so the common case costs exactly what it did before. That conditional is
asserted here, because the alternative is one extra rate-limited request per
filer per run for nothing.
"""

from __future__ import annotations

import json

import pytest

from chartgen.ingest.edgar import (
    EdgarClient,
    SecError,
    all_filings,
    filings_from_arrays,
    recent_filings,
    submission_shards,
)

CIK = "0000320193"


def _arrays(entries):
    """entries: [(accession, form, filing_date, report_date, doc)]"""
    return {
        "accessionNumber": [e[0] for e in entries],
        "form": [e[1] for e in entries],
        "filingDate": [e[2] for e in entries],
        "reportDate": [e[3] for e in entries],
        "primaryDocument": [e[4] for e in entries],
    }


#: What `recent` holds: the last three 10-Ks plus some 10-Qs and 8-Ks.
RECENT = _arrays([
    ("0000320193-26-000081", "10-Q", "2026-05-02", "2026-03-28", "q2.htm"),
    ("0000320193-26-000026", "10-K", "2026-11-01", "2026-09-26", "aapl-2026.htm"),
    ("0000320193-25-000073", "10-K", "2025-10-31", "2025-09-27", "aapl-2025.htm"),
    ("0000320193-24-000123", "10-K", "2024-11-01", "2024-09-28", "aapl-2024.htm"),
    ("0000320193-24-000050", "8-K", "2024-08-01", "2024-08-01", "8k.htm"),
])

#: Shard 001: the next two years back.
SHARD_001 = _arrays([
    ("0000320193-23-000106", "10-K", "2023-11-03", "2023-09-30", "aapl-2023.htm"),
    ("0000320193-22-000108", "10-K", "2022-10-28", "2022-09-24", "aapl-2022.htm"),
    ("0000320193-22-000007", "10-Q", "2022-01-28", "2021-12-25", "q1.htm"),
])

#: Shard 002: older still.
SHARD_002 = _arrays([
    ("0000320193-21-000105", "10-K", "2021-10-29", "2021-09-25", "aapl-2021.htm"),
    ("0000320193-20-000096", "10-K", "2020-10-30", "2020-09-26", "aapl-2020.htm"),
])

SUBMISSIONS = {
    "cik": 320193,
    "name": "Apple Inc.",
    "filings": {
        "recent": RECENT,
        "files": [
            # Deliberately listed oldest-first, so the newest-first sort is
            # actually exercised rather than coincidentally satisfied.
            {"name": "CIK0000320193-submissions-002.json",
             "filingCount": 2, "filingFrom": "2020-01-01", "filingTo": "2021-12-31"},
            {"name": "CIK0000320193-submissions-001.json",
             "filingCount": 3, "filingFrom": "2022-01-01", "filingTo": "2023-12-31"},
        ],
    },
}


class ShardTransport:
    """Serves the main payload and the two shards. Records every URL."""

    def __init__(self, fail: set[str] | None = None):
        self.urls: list[str] = []
        self.fail = fail or set()

    def fetch(self, url: str, headers: dict[str, str], timeout: float):
        self.urls.append(url)
        name = url.rsplit("/", 1)[-1]
        if name in self.fail:
            return 500, b"server error", {}
        if name == f"CIK{CIK}.json":
            return 200, json.dumps(SUBMISSIONS).encode(), {}
        if name == "CIK0000320193-submissions-001.json":
            return 200, json.dumps(SHARD_001).encode(), {}
        if name == "CIK0000320193-submissions-002.json":
            return 200, json.dumps(SHARD_002).encode(), {}
        return 404, b"not found", {}

    def shard_requests(self) -> list[str]:
        return [u for u in self.urls if "submissions-" in u]


def _client(fail: set[str] | None = None):
    transport = ShardTransport(fail)
    client = EdgarClient(user_agent="Test Runner test@example.com",
                         transport=transport, max_retries=0)
    return client, transport


# ---------------------------------------------------------------------------
# the gap itself
# ---------------------------------------------------------------------------
def test_recent_alone_cannot_satisfy_five_years():
    """The original behaviour, kept as a function and now named honestly."""
    assert len(recent_filings(SUBMISSIONS, "10-K", limit=5)) == 3


def test_all_filings_reaches_back_through_shards():
    client, _ = _client()
    filings = all_filings(client, SUBMISSIONS, "10-K", limit=5)
    assert [f["report_date"] for f in filings] == [
        "2026-09-26", "2025-09-27", "2024-09-28", "2023-09-30", "2022-09-24"]


def test_it_can_reach_further_than_one_shard():
    client, _ = _client()
    filings = all_filings(client, SUBMISSIONS, "10-K", limit=7)
    assert len(filings) == 7
    assert filings[-1]["report_date"] == "2020-09-26"


def test_only_the_requested_form_comes_back():
    client, _ = _client()
    filings = all_filings(client, SUBMISSIONS, "10-K", limit=7)
    assert all(f["form"] == "10-K" for f in filings)
    accessions = {f["accession"] for f in filings}
    assert "0000320193-26-000081" not in accessions  # a 10-Q
    assert "0000320193-24-000050" not in accessions  # an 8-K


# ---------------------------------------------------------------------------
# and it must not cost a request when it is not needed
# ---------------------------------------------------------------------------
def test_no_shard_is_fetched_when_recent_already_suffices():
    """The conditional that keeps the common case free.

    One needless rate-limited request per filer per run, across 100 filers, is
    the difference between a polite client and an impolite one.
    """
    client, transport = _client()
    filings = all_filings(client, SUBMISSIONS, "10-K", limit=3)
    assert len(filings) == 3
    assert transport.shard_requests() == []


def test_shards_are_read_newest_first_and_stop_early():
    """Asking for 4 must touch shard 001 and never shard 002."""
    client, transport = _client()
    filings = all_filings(client, SUBMISSIONS, "10-K", limit=4)
    assert len(filings) == 4
    requested = transport.shard_requests()
    assert len(requested) == 1
    assert requested[0].endswith("submissions-001.json")


def test_shard_ordering_is_by_filing_to_descending():
    shards = submission_shards(SUBMISSIONS)
    assert [s["name"] for s in shards] == [
        "CIK0000320193-submissions-001.json",
        "CIK0000320193-submissions-002.json",
    ]


# ---------------------------------------------------------------------------
# failure handling
# ---------------------------------------------------------------------------
def test_a_failing_shard_is_reported_not_fatal():
    """Partial history beats none, but the failure must be visible."""
    client, _ = _client(fail={"CIK0000320193-submissions-001.json"})
    filings = all_filings(client, SUBMISSIONS, "10-K", limit=5)
    # Shard 002 still contributes, so we get more than recent alone.
    assert len(filings) > 3
    assert "shard_errors" in filings[0]
    assert any("submissions-001" in e for e in filings[0]["shard_errors"])


def test_no_shards_listed_is_not_an_error():
    payload = {"cik": 320193, "filings": {"recent": RECENT, "files": []}}
    client, transport = _client()
    filings = all_filings(client, payload, "10-K", limit=5)
    assert len(filings) == 3
    assert transport.shard_requests() == []


def test_duplicate_accessions_across_sources_are_dropped():
    """A shard overlapping `recent` must not double-count a filing."""
    payload = {
        "cik": 320193,
        "filings": {
            "recent": RECENT,
            "files": [{"name": "CIK0000320193-submissions-001.json",
                       "filingTo": "2026-12-31"}],
        },
    }
    overlapping = _arrays([
        # already in recent
        ("0000320193-24-000123", "10-K", "2024-11-01", "2024-09-28", "aapl-2024.htm"),
        ("0000320193-23-000106", "10-K", "2023-11-03", "2023-09-30", "aapl-2023.htm"),
    ])

    class T(ShardTransport):
        def fetch(self, url, headers, timeout):
            self.urls.append(url)
            if "submissions-001" in url:
                return 200, json.dumps(overlapping).encode(), {}
            return 200, json.dumps(payload).encode(), {}

    client = EdgarClient(user_agent="Test Runner test@example.com", transport=T())
    filings = all_filings(client, payload, "10-K", limit=5)
    accessions = [f["accession"] for f in filings]
    assert len(accessions) == len(set(accessions))
    assert accessions.count("0000320193-24-000123") == 1


# ---------------------------------------------------------------------------
# provenance and the array parser
# ---------------------------------------------------------------------------
def test_each_filing_records_where_it_came_from():
    client, _ = _client()
    filings = all_filings(client, SUBMISSIONS, "10-K", limit=5)
    by_source: dict[str, int] = {}
    for f in filings:
        by_source[f["source"]] = by_source.get(f["source"], 0) + 1
    assert by_source["recent"] == 3
    assert by_source["CIK0000320193-submissions-001.json"] == 2


def test_mismatched_array_lengths_raise_rather_than_truncate():
    broken = dict(RECENT)
    broken["form"] = broken["form"][:2]
    with pytest.raises(SecError) as excinfo:
        filings_from_arrays(broken, "10-K", source="shard-x")
    assert "shard-x" in str(excinfo.value)


def test_arrays_without_the_required_keys_yield_nothing():
    assert filings_from_arrays({}, "10-K") == []
    assert filings_from_arrays({"form": ["10-K"]}, "10-K") == []


def test_a_shard_name_with_a_path_is_refused():
    """The name comes from EDGAR's payload, which is still outside input."""
    client, _ = _client()
    for bad in ("../secrets.json", "/etc/passwd.json", "sub/dir.json", "notjson"):
        with pytest.raises(ValueError):
            client.submissions_file(bad)

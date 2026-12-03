"""SEC EDGAR client.

Written against the SEC's fair-access rules, which are enforced and unusually
strict about two things:

**Identification.** Every request must carry a ``User-Agent`` naming the
requester with a contact address. An unidentified client gets HTTP 403, not a
throttle, so a missing User-Agent looks like a permissions bug rather than a
policy violation. ``Settings.require_sec_user_agent`` fails before the first
request instead.

**Rate.** 10 requests/second per IP. Exceeding it returns 429, and sustained
abuse gets the connection reset rather than answered, so the client stays under
the limit by default (8/s) and backs off on 429 with ``Retry-After`` honoured.

Implementation notes
--------------------
Built on ``urllib.request`` rather than httpx or requests, so ingestion has no
third-party HTTP dependency and runs on a bare Python install. The transport sits
behind the ``Transport`` protocol so the test suite injects a fake and the whole
ingestion path is testable with no network at all -- which matters, because the
alternative is a test suite that hammers a government API.

gzip is requested explicitly and decompressed here. ``companyfacts`` for a large
filer is several megabytes of JSON and compresses by roughly 10x; urllib does not
negotiate encoding on its own.
"""

from __future__ import annotations

import gzip
import json
import random
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

DATA_BASE = "https://data.sec.gov"
WWW_BASE = "https://www.sec.gov"
TICKER_FILE = f"{WWW_BASE}/files/company_tickers.json"


class SecError(RuntimeError):
    """Base for EDGAR failures."""


class SecNotFound(SecError):
    """404. For companyfacts this usually means the filer has no XBRL data."""


class SecForbidden(SecError):
    """403. Almost always a missing or unacceptable User-Agent."""


class SecRateLimited(SecError):
    """429 after exhausting retries."""


def pad_cik(cik: str | int) -> str:
    """``320193`` or ``'AAPL's cik'`` -> ``'0000320193'``."""
    digits = "".join(ch for ch in str(cik) if ch.isdigit())
    if not digits:
        raise ValueError(f"no digits in CIK {cik!r}")
    if len(digits) > 10:
        raise ValueError(f"CIK {cik!r} has more than 10 digits")
    return digits.zfill(10)


def accession_nodashes(accession: str) -> str:
    return accession.replace("-", "")


@runtime_checkable
class Transport(Protocol):
    def fetch(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        """Return ``(status, body, headers)``. Must not raise for HTTP errors."""
        ...


class UrllibTransport:
    def fetch(
        self, url: str, headers: dict[str, str], timeout: float
    ) -> tuple[int, bytes, dict[str, str]]:
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
                resp_headers = {k.lower(): v for k, v in response.headers.items()}
                status = int(response.status)
        except urllib.error.HTTPError as exc:
            body = exc.read() if hasattr(exc, "read") else b""
            resp_headers = {k.lower(): v for k, v in (exc.headers or {}).items()}
            status = int(exc.code)
        except urllib.error.URLError as exc:
            raise SecError(f"network error fetching {url}: {exc.reason}") from exc

        if resp_headers.get("content-encoding", "").lower() == "gzip":
            try:
                body = gzip.decompress(body)
            except (OSError, EOFError):
                pass  # some error bodies claim gzip without being gzipped
        return status, body, resp_headers


class RateLimiter:
    """Sliding-window limiter. Caps requests per second rather than spacing them
    evenly, so a burst of small requests is not slowed unnecessarily while the
    per-second ceiling still holds."""

    def __init__(self, per_second: float):
        self.per_second = max(0.1, float(per_second))
        self._times: deque[float] = deque()

    def acquire(self) -> float:
        waited = 0.0
        while True:
            now = time.monotonic()
            while self._times and now - self._times[0] >= 1.0:
                self._times.popleft()
            if len(self._times) < self.per_second:
                self._times.append(now)
                return waited
            sleep_for = 1.0 - (now - self._times[0]) + 0.001
            time.sleep(max(0.0, sleep_for))
            waited += max(0.0, sleep_for)


@dataclass
class EdgarClient:
    user_agent: str
    rate_limit: float = 8.0
    timeout: float = 30.0
    max_retries: int = 4
    transport: Transport = field(default_factory=UrllibTransport)
    #: Populated as requests are made; written into the ingestion report.
    stats: dict[str, Any] = field(default_factory=lambda: {
        "requests": 0, "retries": 0, "rate_limit_waits": 0.0,
        "bytes": 0, "not_found": 0, "status_counts": {},
    })

    def __post_init__(self) -> None:
        if not self.user_agent or "@" not in self.user_agent:
            raise ValueError(
                "SEC requires a User-Agent of the form 'Name email@example.com'. "
                "Unidentified requests are answered 403."
            )
        self._limiter = RateLimiter(self.rate_limit)

    # ------------------------------------------------------------------ core
    def get_bytes(self, url: str) -> bytes:
        headers = {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip, deflate",
            # SEC asks clients to send a Host header matching the endpoint.
            "Host": url.split("/")[2],
        }
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self.stats["rate_limit_waits"] += self._limiter.acquire()
            status, body, resp_headers = self.transport.fetch(url, headers, self.timeout)
            self.stats["requests"] += 1
            self.stats["status_counts"][str(status)] = (
                self.stats["status_counts"].get(str(status), 0) + 1
            )

            if status == 200:
                self.stats["bytes"] += len(body)
                return body
            if status == 404:
                self.stats["not_found"] += 1
                raise SecNotFound(f"404 for {url}")
            if status == 403:
                raise SecForbidden(
                    f"403 for {url}. The SEC rejects requests without an "
                    f"identifying User-Agent; current value is {self.user_agent!r}."
                )
            if status in (429, 503) or 500 <= status < 600:
                last_error = SecRateLimited(f"{status} for {url}")
                if attempt >= self.max_retries:
                    break
                # Honour Retry-After when present, else exponential backoff with
                # jitter. Jitter matters because four GPU workers ingesting in
                # parallel would otherwise retry in lockstep.
                retry_after = resp_headers.get("retry-after")
                if retry_after and retry_after.strip().isdigit():
                    delay = float(retry_after.strip())
                else:
                    delay = min(60.0, (2.0**attempt)) + random.uniform(0, 0.5)
                self.stats["retries"] += 1
                time.sleep(delay)
                continue
            raise SecError(f"unexpected status {status} for {url}")

        raise last_error or SecError(f"failed to fetch {url}")

    def get_json(self, url: str) -> Any:
        raw = self.get_bytes(url)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            head = raw[:200].decode("utf-8", "replace")
            raise SecError(f"non-JSON response from {url}: {head!r}") from exc

    # ------------------------------------------------------------- endpoints
    def company_tickers(self) -> dict[str, str]:
        """``{'AAPL': '0000320193', ...}``.

        The file is a dict keyed by row index, not a list, which is a shape worth
        asserting against rather than assuming.
        """
        raw = self.get_json(TICKER_FILE)
        if not isinstance(raw, dict):
            raise SecError(f"company_tickers.json was {type(raw).__name__}, expected object")
        out: dict[str, str] = {}
        for entry in raw.values():
            ticker = str(entry.get("ticker", "")).upper().strip()
            cik = entry.get("cik_str")
            if ticker and cik is not None:
                out[ticker] = pad_cik(cik)
        return out

    def submissions(self, cik: str | int) -> dict[str, Any]:
        return self.get_json(f"{DATA_BASE}/submissions/CIK{pad_cik(cik)}.json")

    def submissions_file(self, name: str) -> dict[str, Any]:
        """An additional submissions shard, by the filename EDGAR gives.

        Served from the same ``/submissions/`` path as the main payload, and the
        body is a bare dict of the same parallel arrays, without the
        ``filings.recent`` nesting.
        """
        safe = str(name).strip().lstrip("/")
        if "/" in safe or ".." in safe or not safe.endswith(".json"):
            raise ValueError(f"unexpected submissions shard name {name!r}")
        return self.get_json(f"{DATA_BASE}/submissions/{safe}")

    def company_facts(self, cik: str | int) -> dict[str, Any]:
        return self.get_json(f"{DATA_BASE}/api/xbrl/companyfacts/CIK{pad_cik(cik)}.json")

    def company_concept(
        self, cik: str | int, tag: str, taxonomy: str = "us-gaap"
    ) -> dict[str, Any]:
        return self.get_json(
            f"{DATA_BASE}/api/xbrl/companyconcept/CIK{pad_cik(cik)}/{taxonomy}/{tag}.json"
        )

    def frames(
        self, tag: str, unit: str = "USD", period: str = "CY2024", taxonomy: str = "us-gaap"
    ) -> dict[str, Any]:
        """One concept across all filers for a period. Not used by the default
        ingest, but the cheapest way to pull a cross-company comparison."""
        return self.get_json(
            f"{DATA_BASE}/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"
        )

    def filing_index(self, cik: str | int, accession: str) -> dict[str, Any]:
        cik_int = int(pad_cik(cik))
        return self.get_json(
            f"{WWW_BASE}/Archives/edgar/data/{cik_int}/"
            f"{accession_nodashes(accession)}/index.json"
        )

    def filing_document(self, cik: str | int, accession: str, filename: str) -> bytes:
        cik_int = int(pad_cik(cik))
        return self.get_bytes(
            f"{WWW_BASE}/Archives/edgar/data/{cik_int}/"
            f"{accession_nodashes(accession)}/{filename}"
        )


def filings_from_arrays(
    arrays: dict[str, Any], form: str = "10-K", source: str = "recent"
) -> list[dict[str, Any]]:
    """Zip EDGAR's column-oriented filing arrays into records of one form.

    ``filings.recent`` and each additional submissions shard share this shape:
    parallel arrays, not a list of records. A length mismatch between the arrays
    is worth catching rather than silently truncating via zip.
    """
    required = ["accessionNumber", "form", "filingDate", "reportDate", "primaryDocument"]
    present = [k for k in required if k in arrays]
    if "accessionNumber" not in present or "form" not in present:
        return []

    lengths = {k: len(arrays[k]) for k in present}
    if len(set(lengths.values())) != 1:
        raise SecError(f"{source} filing arrays have mismatched lengths: {lengths}")

    out: list[dict[str, Any]] = []
    for i in range(lengths[present[0]]):
        if arrays["form"][i] != form:
            continue
        out.append(
            {
                "accession": arrays["accessionNumber"][i],
                "form": arrays["form"][i],
                "filing_date": arrays.get("filingDate", [None] * (i + 1))[i],
                "report_date": arrays.get("reportDate", [None] * (i + 1))[i],
                "primary_document": arrays.get("primaryDocument", [None] * (i + 1))[i],
                "source": source,
            }
        )
    return out


def recent_filings(
    submissions: dict[str, Any], form: str = "10-K", limit: int | None = None
) -> list[dict[str, Any]]:
    """Filings of one form from ``filings.recent`` only.

    ``filings.recent`` is **capped**, so for a prolific filer it holds roughly
    the last year or the last thousand filings, whichever is larger. Apple's
    payload yields three 10-Ks here with one unread shard behind it. Use
    ``all_filings`` when more history than that is wanted.
    """
    recent = (submissions.get("filings") or {}).get("recent") or {}
    out = filings_from_arrays(recent, form, source="recent")
    out.sort(key=lambda r: r.get("report_date") or "", reverse=True)
    return out[:limit] if limit else out


def submission_shards(submissions: dict[str, Any]) -> list[dict[str, Any]]:
    """The additional submissions files, newest first.

    ``filings.files`` entries carry ``name``, ``filingCount``, ``filingFrom``
    and ``filingTo``. Sorted by ``filingTo`` descending so a caller wanting
    recent history fetches the newest shard first and can stop early, which
    matters because each shard is a separate rate-limited request.
    """
    files = (submissions.get("filings") or {}).get("files") or []
    shards = [f for f in files if isinstance(f, dict) and f.get("name")]
    shards.sort(key=lambda f: str(f.get("filingTo") or ""), reverse=True)
    return shards


def all_filings(
    client: "EdgarClient",
    submissions: dict[str, Any],
    form: str = "10-K",
    limit: int | None = None,
    max_shards: int = 8,
) -> list[dict[str, Any]]:
    """Filings of one form, reading additional shards only when needed.

    ``filings.recent`` is tried first and, if it already satisfies ``limit``, no
    shard is fetched at all -- so the common case costs exactly what it did
    before. Shards are then read newest-first until the limit is met.

    Each record carries ``source``, either ``'recent'`` or the shard's filename,
    so the ingestion report can say where its history came from. A shard that
    fails to fetch is skipped rather than aborting the filer, because partial
    history is more useful than none.
    """
    out = recent_filings(submissions, form)
    errors: list[str] = []
    if limit is None or len(out) < limit:
        seen = {r["accession"] for r in out}
        for shard in submission_shards(submissions)[:max_shards]:
            if limit is not None and len(out) >= limit:
                break
            name = str(shard["name"])
            try:
                arrays = client.submissions_file(name)
            except SecError as exc:
                errors.append(f"{name}: {exc}")
                continue
            for record in filings_from_arrays(arrays, form, source=name):
                if record["accession"] not in seen:
                    seen.add(record["accession"])
                    out.append(record)
            out.sort(key=lambda r: r.get("report_date") or "", reverse=True)

    out.sort(key=lambda r: r.get("report_date") or "", reverse=True)
    if errors:
        # Attached to the first record rather than raised, so a caller that does
        # not care is unaffected and one that does can report it.
        out = out[:limit] if limit else out
        if out:
            out[0] = {**out[0], "shard_errors": errors}
        return out
    return out[:limit] if limit else out

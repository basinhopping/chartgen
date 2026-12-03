"""The retrieval specialist: question in, passages out.

Vector search over ``chunks.embedding`` with pgvector's cosine operator
(``<=>``), optionally filtered by company, section or fiscal year.

Two details that decide whether this works in practice.

**The filter has to be in the SQL, not applied afterwards.** Retrieving the
global top-k and then discarding everything from the wrong company returns zero
rows whenever the question is about a company that is not dominant in the
corpus. The filter goes in the WHERE clause so the top-k is taken *within* the
filtered set.

**Filtering changes what the HNSW index can do.** An HNSW scan is approximate and
walks a fixed budget of candidates; a selective WHERE clause can exhaust that
budget before finding k matching rows, returning fewer than requested. pgvector
0.8 handles this with ``hnsw.iterative_scan``, which is enabled per-session here
rather than globally so the behaviour is visible in the trace. Without it, a
filtered query silently under-returns, which looks like "the corpus has nothing
about this" rather than "the index gave up early".
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

#: Ticker-like tokens that are really English words, so a question mentioning
#: them is not a company filter. Checked before treating an uppercase token as a
#: ticker.
_TICKER_STOPWORDS = frozenset({
    "A", "I", "AND", "OR", "THE", "FOR", "ALL", "ANY", "NEW", "NOW", "SEC",
    "USD", "FY", "Q1", "Q2", "Q3", "Q4", "CEO", "CFO", "GAAP", "MD", "AI",
    "IT", "IS", "IN", "ON", "TO", "OF", "VS", "AT", "BY", "DO", "SO", "IF",
})

#: Legal-form words that carry no identifying information. "Apple Inc." and
#: "Apple" must resolve to the same company.
_CORP_SUFFIXES = frozenset({
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd",
    "limited", "plc", "llc", "lp", "holdings", "holding", "group", "sa", "nv",
    "ag", "de", "class", "common", "stock",
})

#: Trailing descriptors that can be dropped to get the name people actually
#: use. "Meta Platforms" -> "meta", "Cisco Systems" -> "cisco". Deliberately
#: short: dropping "Instruments" from "Texas Instruments" would leave "texas",
#: and dropping "Devices" from "Advanced Micro Devices" would leave "advanced",
#: both of which appear in filing prose for unrelated reasons.
_NAME_DESCRIPTORS = frozenset({
    "platforms", "systems", "technologies", "networks", "communications",
    "solutions",
})

#: Names people use that appear nowhere in the registrant's legal name.
_COMPANY_ALIASES: dict[str, str] = {
    "google": "GOOGL",
    "facebook": "META",
}


def company_match_keys(name: str) -> list[str]:
    """Phrases in a question that should resolve to this registrant.

    EDGAR gives legal names ("Amazon.com, Inc.", "QUALCOMM INC/DE") and people
    write "Amazon" and "Qualcomm". Returns the normalized full name plus, when
    the remainder is a known descriptor, the short form.
    """
    cleaned = re.sub(r"[^a-z0-9.\s]", " ", name.lower())
    words = [w for w in cleaned.split() if w.strip(".") not in _CORP_SUFFIXES]
    if not words:
        return []
    keys = [" ".join(words)]
    # "amazon.com" -> "amazon"
    if "." in words[0]:
        head = words[0].split(".")[0]
        if len(head) >= 3:
            keys.append(head)
    # "meta platforms" -> "meta"
    if len(words) > 1 and words[-1] in _NAME_DESCRIPTORS:
        short = " ".join(words[:-1])
        if short and short not in keys:
            keys.append(short)
    return keys


def build_company_index(rows: "list[tuple[str, str]]") -> dict[str, str]:
    """``[(ticker, legal_name)]`` -> ``{match phrase: ticker}``, plus aliases."""
    index: dict[str, str] = {}
    for ticker, name in rows:
        if not ticker or not name:
            continue
        for key in company_match_keys(str(name)):
            index.setdefault(key, str(ticker).upper())
    for alias, ticker in _COMPANY_ALIASES.items():
        if ticker in {t for t in index.values()}:
            index.setdefault(alias, ticker)
    return index


SECTION_CUES: dict[str, tuple[str, ...]] = {
    "item1a": ("risk", "risks", "risk factor", "risk factors", "threat",
               "threats", "warn", "warning", "concern", "exposure", "mitigat"),
    "item7": ("md&a", "management discussion", "management's discussion",
              "outlook", "attribut", "explain", "driver", "drivers",
              "performance", "liquidity", "commentary"),
}


@dataclass
class Passage:
    chunk_id: int
    cik: str
    ticker: str | None
    company: str | None
    accession: str
    section: str
    fiscal_year: int | None
    chunk_index: int
    content: str
    distance: float

    @property
    def similarity(self) -> float:
        """Cosine similarity. pgvector's ``<=>`` returns cosine *distance*."""
        return 1.0 - self.distance

    def to_dict(self, max_chars: int = 600) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "ticker": self.ticker,
            "company": self.company,
            "section": self.section,
            "fiscal_year": self.fiscal_year,
            "similarity": round(self.similarity, 4),
            "content": self.content[:max_chars]
            + ("..." if len(self.content) > max_chars else ""),
        }


@dataclass
class RetrievalResult:
    ok: bool
    passages: list[Passage] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    seconds: float = 0.0
    requested_k: int = 8
    #: True when the index returned fewer rows than asked for.
    under_returned: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_passages": len(self.passages),
            "requested_k": self.requested_k,
            "under_returned": self.under_returned,
            "filters": self.filters,
            "error": self.error,
            "seconds": round(self.seconds, 4),
            "passages": [p.to_dict() for p in self.passages],
        }


def infer_filters(
    question: str,
    known_tickers: set[str] | None = None,
    company_index: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Pull company, section and year filters out of the question text.

    Deliberately conservative: a filter that fires wrongly removes the only
    passages that could answer the question, which is worse than no filter at
    all. So a company filter is applied only on an exact ticker match or an
    exact company-name match, never on a fuzzy one.

    **The company-name half of that was unimplemented until 2026-11-09.** The
    branch existed as a ``pass`` under a comment describing what it should do,
    and the docstring described behaviour the code did not have. Nothing caught
    it, because with a single-company corpus an unfiltered vector search returns
    that company's text anyway. The first ten-question probe against a 16-filer
    corpus returned three Netflix passages about AWS for "How does Amazon
    describe labour relations?", three Broadcom passages for a question about
    Intel, and three Qualcomm passages for a question about Cisco. Plausible
    text, wrong company, no error.

    Filtering to a company with no chunks now returns nothing rather than
    another company's prose. That is the right outcome: an empty answer is
    visibly empty, where a confident answer about the wrong registrant is not.
    """
    filters: dict[str, Any] = {}
    lowered = question.lower()

    if known_tickers or company_index:
        found = [
            token for token in re.findall(r"\b[A-Z]{1,5}\b", question)
            if token in (known_tickers or set()) and token not in _TICKER_STOPWORDS
        ]
        how = "ticker_symbol" if found else None
        if not found and company_index:
            # Company names, matched longest-first so "Advanced Micro Devices"
            # is not beaten by a shorter key, and on word boundaries so
            # "Meta" does not match "metadata".
            for key in sorted(company_index, key=len, reverse=True):
                if re.search(rf"\b{re.escape(key)}\b", lowered):
                    ticker = company_index[key]
                    if ticker not in found:
                        found.append(ticker)
                        how = "company_name"
        if found:
            filters["tickers"] = sorted(set(found))
            filters["ticker_match"] = how

    years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", question)]
    if len(years) == 1:
        filters["fiscal_year"] = years[0]
    elif len(years) >= 2:
        filters["year_range"] = [min(years), max(years)]

    scores = {
        section: sum(1 for cue in cues if cue in lowered)
        for section, cues in SECTION_CUES.items()
    }
    best = max(scores, key=lambda k: scores[k])
    # Only filter by section when one is clearly indicated; a tie means the
    # question could be answered from either, so search both.
    if scores[best] > 0 and scores[best] > max(
        (v for k, v in scores.items() if k != best), default=0
    ):
        filters["section"] = best
    return filters


@dataclass
class RetrievalSpecialist:
    embedder: Any
    connect: Callable[[], Any] | None = None
    top_k: int = 8
    #: Cosine similarity floor. Below this a passage is noise, and including it
    #: gives the narrator irrelevant text to summarise confidently.
    min_similarity: float = 0.25
    known_tickers: set[str] = field(default_factory=set)
    #: ``{match phrase: ticker}`` from the corpus's own company names, so a
    #: question naming a company in words filters to it. Populated by
    #: ``load_tickers``.
    company_index: dict[str, str] = field(default_factory=dict)
    use_iterative_scan: bool = True

    def run(self, question: str, top_k: int | None = None) -> RetrievalResult:
        started = time.perf_counter()
        k = top_k or self.top_k
        result = RetrievalResult(ok=False, requested_k=k)

        if self.connect is None:
            result.error = (
                "no database connection was configured for the retrieval "
                "specialist (RetrievalSpecialist.connect is None)"
            )
            result.seconds = time.perf_counter() - started
            return result

        filters = infer_filters(
            question, self.known_tickers or None, self.company_index or None
        )
        result.filters = filters

        try:
            vector = self.embedder.embed_query(question)
        except Exception as exc:
            result.error = f"embedding failed: {type(exc).__name__}: {exc}"
            result.seconds = time.perf_counter() - started
            return result

        where: list[str] = ["ch.embedding IS NOT NULL"]
        params: list[Any] = []
        if filters.get("tickers"):
            where.append("c.ticker = ANY(%s)")
            params.append(filters["tickers"])
        if filters.get("section"):
            where.append("ch.section = %s")
            params.append(filters["section"])
        if filters.get("fiscal_year"):
            where.append("ch.fiscal_year = %s")
            params.append(filters["fiscal_year"])
        elif filters.get("year_range"):
            where.append("ch.fiscal_year BETWEEN %s AND %s")
            params.extend(filters["year_range"])

        sql = f"""
            SELECT ch.id, ch.cik, c.ticker, c.name AS company, ch.accession,
                   ch.section, ch.fiscal_year, ch.chunk_index, ch.content,
                   ch.embedding <=> %s::vector AS distance
            FROM chunks ch
            JOIN companies c ON c.cik = ch.cik
            WHERE {' AND '.join(where)}
            ORDER BY ch.embedding <=> %s::vector
            LIMIT %s
        """
        vec_param = list(float(v) for v in vector)
        bind = [vec_param, *params, vec_param, k]

        try:
            conn = self.connect()
        except Exception as exc:
            result.error = f"could not connect to the database: {exc}"
            result.seconds = time.perf_counter() - started
            return result

        try:
            with conn.cursor() as cur:
                if self.use_iterative_scan:
                    # Per-session, not global: a filtered HNSW scan can exhaust
                    # its candidate budget and return fewer than k rows, which
                    # reads as "nothing in the corpus" rather than "index gave
                    # up". relaxed_order is enough since results are re-sorted
                    # by distance below.
                    try:
                        cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                    except Exception:
                        pass  # older pgvector; the plain scan still works
                cur.execute(sql, bind)
                rows = cur.fetchall()
                names = [d[0] for d in cur.description]
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {str(exc).strip()[:400]}"
            result.seconds = time.perf_counter() - started
            return result
        finally:
            try:
                conn.close()
            except Exception:
                pass

        passages: list[Passage] = []
        for row in rows:
            record = dict(zip(names, row))
            distance = float(record["distance"])
            passage = Passage(
                chunk_id=int(record["id"]),
                cik=str(record["cik"]),
                ticker=record.get("ticker"),
                company=record.get("company"),
                accession=str(record["accession"]),
                section=str(record["section"]),
                fiscal_year=record.get("fiscal_year"),
                chunk_index=int(record["chunk_index"]),
                content=str(record["content"]),
                distance=distance,
            )
            if passage.similarity >= self.min_similarity:
                passages.append(passage)

        passages.sort(key=lambda p: p.distance)
        result.passages = passages
        result.ok = True
        result.under_returned = len(rows) < k
        result.seconds = time.perf_counter() - started
        return result

    def load_tickers(self) -> set[str]:
        """Cache the corpus ticker list and name index, for filter inference.

        Both come from the corpus itself rather than a hardcoded table, so the
        index covers exactly the companies that are actually ingested and
        nothing else.
        """
        if self.connect is None:
            return set()
        try:
            conn = self.connect()
        except Exception:
            return set()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT ticker, name FROM companies WHERE ticker IS NOT NULL"
                )
                rows = [(str(r[0]).upper(), str(r[1] or "")) for r in cur.fetchall()]
            self.known_tickers = {t for t, _ in rows}
            self.company_index = build_company_index(rows)
        except Exception:
            self.known_tickers = set()
            self.company_index = {}
        finally:
            try:
                conn.close()
            except Exception:
                pass
        return self.known_tickers

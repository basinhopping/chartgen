#!/usr/bin/env python
"""Why did section extraction miss this filer?

The 16-filer ingest on 2026-11-09 hit 0.9362 on Item 1A and Item 7, and every
single failure was Intel: three filings, both sections, all reported as "heading
found but extracted span below minimum length". That message says a heading
pattern matched somewhere and the best span was still under 2,000 characters,
which is consistent with several quite different causes:

* the body heading is styled without its ``Item`` prefix, so only the contents
  entry matches and the only span available is the contents row itself;
* the section is incorporated by reference to an exhibit, so the body really is
  one line long;
* the item numbering differs, for instance risk factors under a different item;
* the primary document is a wrapper and the prose lives in a separate file.

Guessing between those is what this script exists to stop. It fetches one filing
and prints every ``Item`` heading the pattern finds with its surrounding text,
the candidate spans the extractor computed, and -- the hypothesis most likely to
be right -- whether a section *title* appears as a heading somewhere with no
``Item`` prefix in front of it.

Needs no GPU and no database.

    python scripts/diagnose_sections.py --ticker INTC
    python scripts/diagnose_sections.py --ticker INTC --years 3 --context 140
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from chartgen.config import Settings  # noqa: E402
from chartgen.ingest.edgar import EdgarClient, recent_filings  # noqa: E402
from chartgen.ingest.sections import (  # noqa: E402
    ITEM_ANY,
    MIN_SECTION_CHARS,
    SECTION_SPECS,
    _item_pattern,
    extract_sections,
    flatten_html,
    foreign_items_in,
)

#: Section titles as filers actually write them, for the no-Item-prefix check.
TITLE_PATTERNS = {
    "item1a": re.compile(r"(?:^|\n)\s*risk\s+factors\s*(?:\n|$)", re.IGNORECASE),
    "item7": re.compile(
        r"(?:^|\n)\s*management['’]s\s+discussion\s+and\s+analysis",
        re.IGNORECASE,
    ),
}


def one_line(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", text)[:limit]


def diagnose(raw: bytes, context: int) -> None:
    text, parser, parser_error = flatten_html(raw)
    print(f"  parser          {parser}" + (f"  ({parser_error})" if parser_error else ""))
    print(f"  flattened chars {len(text):,}")
    print(f"  min_section     {MIN_SECTION_CHARS:,}")

    # ---------------------------------------------------------------- headings
    matches = list(ITEM_ANY.finditer(text))
    print(f"\n  every 'Item N' heading the pattern finds ({len(matches)}):")
    if not matches:
        print("    NONE. The pattern requires the heading to start a line after "
              "flattening. If the document is one long line, that is the cause.")
    for m in matches[:60]:
        start = max(0, m.start() - 20)
        print(f"    @{m.start():>8}  item {m.group(1):<4}  "
              f"{one_line(text[start:m.end() + context], context)!r}")
    if len(matches) > 60:
        print(f"    ... and {len(matches) - 60} more")

    # -------------------------------------------------------- candidate spans
    extracted = extract_sections(raw)
    for key, spec in SECTION_SPECS.items():
        print(f"\n  {key} ({spec['title']})")
        starts = sorted(
            m.end() for item in spec["start"] for m in _item_pattern(item).finditer(text)
        )
        ends = sorted(
            m.start() for item in spec["end"] for m in _item_pattern(item).finditer(text)
        )
        print(f"    start candidates (Item {'/'.join(spec['start'])}): "
              f"{len(starts)} at {starts[:8]}")
        print(f"    end candidates   (Item {'/'.join(spec['end'])}): "
              f"{len(ends)} at {ends[:8]}")
        for s in starts:
            after = [e for e in ends if e > s]
            end = min(after) if after else len(text)
            span = text[s:end]
            foreign = foreign_items_in(span, spec["start"])
            verdict = "clean" if not foreign else f"contains items {foreign[:6]}"
            print(f"      start @{s:>8} -> end @{end:>8}  span {end - s:>8,} chars"
                  f"  {'OK' if end - s >= MIN_SECTION_CHARS else 'too short'}  {verdict}")
            print(f"        {one_line(span[:context], context)!r}")

        section = extracted["sections"].get(key)
        if section is None:
            print(f"    RESULT: missed. {extracted['misses'].get(key)}")
        else:
            print(f"    RESULT: {section.char_len:,} chars via {section.method}")

        # ------------------------------------------- the main hypothesis test
        title_re = TITLE_PATTERNS.get(key)
        if title_re is None:
            continue
        hits = list(title_re.finditer(text))
        bare = []
        for m in hits:
            # Is there an "Item <n>" heading immediately before this title?
            window = text[max(0, m.start() - 60):m.start()]
            if not re.search(r"item\s*\d{1,2}[A-C]?\s*[.:\-–—]?\s*$",
                             window, re.IGNORECASE):
                bare.append(m)
        print(f"    title '{spec['title'][:34]}' appears as a heading "
              f"{len(hits)} time(s), {len(bare)} of them with NO 'Item' prefix")
        for m in bare[:6]:
            print(f"      @{m.start():>8}  "
                  f"{one_line(text[m.start():m.start() + context], context)!r}")
        if bare and section is None:
            print("    >>> LIKELY CAUSE: the body heading carries no Item number, "
                  "so only the contents entry matches the Item pattern.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--years", type=int, default=1,
                    help="how many recent 10-K filings to diagnose")
    ap.add_argument("--context", type=int, default=100,
                    help="characters of context to show per heading")
    args = ap.parse_args(argv)

    settings = Settings.load()
    client = EdgarClient(
        user_agent=settings.require_sec_user_agent(),
        rate_limit=settings.sec_rate_limit,
        timeout=settings.sec_timeout,
        max_retries=settings.sec_max_retries,
    )

    ticker = args.ticker.strip().upper()
    cik = client.company_tickers().get(ticker)
    if cik is None:
        print(f"{ticker} not in company_tickers.json")
        return 2

    submissions = client.submissions(cik)
    filings = recent_filings(submissions, "10-K", limit=args.years)
    print(f"{submissions.get('name')}  CIK {cik}  {len(filings)} 10-K filing(s)")

    for filing in filings:
        print("\n" + "=" * 78)
        print(f"{filing['accession']}  report {filing['report_date']}  "
              f"doc {filing['primary_document']}")
        print("=" * 78)
        if not filing.get("primary_document"):
            print("  no primary document")
            continue
        raw = client.filing_document(cik, filing["accession"], filing["primary_document"])
        print(f"  raw bytes       {len(raw):,}")
        diagnose(raw, args.context)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

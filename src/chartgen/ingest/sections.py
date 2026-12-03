"""Extracting Item 1A (Risk Factors) and Item 7 (MD&A) from a 10-K.

This is the messiest step in the pipeline and the one with no clean solution, so
the heuristics are written down rather than buried.

The table-of-contents problem
-----------------------------
Every 10-K mentions "Item 1A. Risk Factors" at least twice: once in the table of
contents near the top, and once as the actual section heading. A regex that takes
the first match returns the table of contents, and what follows it is the *next
TOC line*, so the extracted "section" is about 40 characters long. That failure is
quiet: you get a row in the database, the ingest reports success, and retrieval
later returns nothing useful.

The first fix was to enumerate every candidate (start, end) pair and keep the one
yielding the most text, on the reasoning that the real section is always far
longer than its TOC entry. A minimum length threshold then rejects a filing where
extraction failed outright, so a bad parse surfaces as a reported miss rather
than a tiny bogus section.

Why longest-span alone is not enough
------------------------------------
Longest-span is only safe while the contents page also supplies the *end* marker
nearby. When a filer's contents table lists ``Item 1A`` but not ``Item 1B``,
``1C`` or ``2`` -- which happens, because some contents pages give item numbers
only for the items the filer considers material -- the nearest end marker after
the contents entry is the *body's* ``Item 1B``. The resulting span runs from the
contents page, through Item 1 (Business), through all of Item 1A, and is
therefore **longer than the correct span**. Longest-span picks it. The result
clears the length threshold, the ingest reports success, and Risk Factors now
begins with the table of contents and the whole Business section.

The discriminator is what the span *contains*. A correct span contains no
heading for a different item. It may well contain repeats of its own heading,
because filings put a running header on every page, so a rule like "reject any
span containing another Item 1A" truncates a correct section to its last
fragment. So:

    prefer the longest span containing no *foreign* item heading;
    fall back to the longest span overall, and say so.

Both branches are exercised by fixtures: the abridged-contents trap, and the
running-header case that punishes over-correction. ``method`` on the result
records which branch fired, so a filing that needed the fallback is visible in
the ingestion report rather than silently trusted.

Other variations handled
------------------------
* ``Item 1A.`` / ``ITEM 1A:`` / ``Item&nbsp;1A`` / ``Item 1A -`` and plain ``Item 1A``
* filers who omit Item 1B, so Item 1A must fall through to Item 2
* incorporation by reference, where Item 7 is a one-line pointer to an exhibit:
  detected by length and reported rather than stored
* inline markup splitting a heading (``It<span>em</span>&nbsp;1B``), which the
  block-level newline injection in ``html_to_text`` already absorbs
"""

from __future__ import annotations

import html as html_module
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

#: Minimum characters for a section to be considered genuinely extracted. Risk
#: Factors in a large-cap 10-K runs tens of thousands of characters; a few
#: hundred means the table of contents or a cross-reference was captured.
MIN_SECTION_CHARS = 2000

#: Elements that imply a line break in the flattened text.
_BLOCK_TAGS = frozenset({
    "p", "div", "br", "hr", "table", "thead", "tbody", "tfoot", "tr", "td", "th",
    "ul", "ol", "li", "dl", "dt", "dd", "section", "article", "header", "footer",
    "blockquote", "pre", "figure", "figcaption", "address", "fieldset",
    "h1", "h2", "h3", "h4", "h5", "h6",
})

SECTION_SPECS: dict[str, dict[str, Any]] = {
    "item1a": {
        "title": "Risk Factors",
        "start": ["1A"],
        # Ordered fallbacks: most filers have 1B, some go straight to 2, and
        # 1C (cybersecurity) exists in filings from 2023 onward.
        "end": ["1B", "1C", "2"],
    },
    "item7": {
        "title": "Management's Discussion and Analysis",
        "start": ["7"],
        "end": ["7A", "8"],
    },
}


def flatten_html(raw: bytes | str) -> tuple[str, str, str]:
    """Flatten filing HTML to text. Returns ``(text, parser, error)``.

    ``parser`` is ``'lxml'`` or ``'regex_fallback'``, and ``error`` carries the
    exception text when the fallback fired. Both are returned rather than
    discarded because a silent fallback is what hid the bug below.

    **lxml must be given bytes.** ``lxml.html.fromstring`` raises
    ``ValueError: Unicode strings with encoding declaration are not supported``
    for any ``str`` carrying an XML encoding declaration, and every iXBRL
    filing opens with one. An earlier version of this function decoded bytes to
    ``str`` first and then handed the ``str`` to lxml, so on real SEC filings
    the parse raised, the ``except`` branch swallowed it, and the regex fallback
    ran every single time. The whole block-boundary treatment below had never
    executed on a real filing; the tell was ``&#160;`` surviving into the stored
    text, because the fallback decoded no entities.
    """
    if isinstance(raw, str):
        # Encode rather than strip the declaration: lxml then reads the
        # declared encoding itself, and nothing depends on guessing right.
        parse_input: bytes = raw.encode("utf-8", "replace")
        decoded = raw
    else:
        parse_input = raw
        decoded = raw.decode("utf-8", errors="replace")

    try:
        from lxml import html as lxml_html

        tree = lxml_html.fromstring(parse_input)
        # XBRL inline tags and script/style carry no prose.
        for bad in tree.xpath("//script | //style"):
            parent = bad.getparent()
            if parent is not None:
                parent.remove(bad)
        # text_content() concatenates across element boundaries with no
        # separator, so "<p>...Risk Factors</p><p>Our business...</p>" comes out
        # as "Risk FactorsOur business". That glues the last word of every block
        # to the first word of the next, which corrupts tokenization and makes
        # those words unretrievable. Block elements therefore get explicit
        # newlines on both sides before flattening. Filings are overwhelmingly
        # table-based, so <td>/<tr> matter as much as <p>.
        for el in tree.iter():
            if isinstance(el.tag, str) and el.tag.lower() in _BLOCK_TAGS:
                el.text = "\n" + (el.text or "")
                el.tail = (el.tail or "") + "\n"
        return _normalize(tree.text_content()), "lxml", ""
    except Exception as exc:
        # Last resort: strip tags with a regex. Worse, but better than failing
        # the whole ingest on one unparseable filing. Entities are unescaped
        # explicitly here, because unlike lxml the regex decodes none.
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", decoded, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", "\n", text)
        text = html_module.unescape(text)
        return _normalize(text), "regex_fallback", f"{type(exc).__name__}: {exc}"


def _normalize(text: str) -> str:
    text = text.replace("\xa0", " ").replace("​", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def html_to_text(raw: bytes | str) -> str:
    """Flatten filing HTML to text, preserving block boundaries.

    Thin wrapper over ``flatten_html`` for callers that do not need to know
    which parser ran.
    """
    return flatten_html(raw)[0]


def _item_pattern(item: str) -> re.Pattern[str]:
    """Match an ``Item <n>`` heading, tolerating the usual punctuation.

    ``(?![0-9A-Z])`` after the number prevents ``Item 1`` from matching
    ``Item 1A`` and ``Item 7`` from matching ``Item 7A``, which would make every
    MD&A section end immediately at its own heading.
    """
    escaped = re.escape(item)
    return re.compile(
        rf"(?:^|\n)\s*item\s*{escaped}(?![0-9A-Za-z])\s*[.:\-–—]?\s*",
        re.IGNORECASE,
    )


#: Standard 10-K section titles, as filers write them when they write them
#: *without* an ``Item`` number.
#:
#: Some registrants organise the body by topic and put a cross-reference index
#: at the back mapping item numbers to page ranges. Intel's FY2025 10-K is one:
#: all 23 ``Item N`` matches in a 575,000-character document sit in the final
#: 2,000 characters, in that index, while the body uses a bare "Risk Factors"
#: heading with a running page header on each page. The only Item-anchored span
#: available is the 25-character index row, which is why every section reported
#: "heading found but span below minimum length".
#:
#: The list is used two ways: a section's own title supplies *start* candidates,
#: and every *other* section's title supplies *end* candidates. Nothing else
#: changes -- the same two-tier longest-clean-span selection then picks the body
#: heading over the contents entry and the running headers, because the
#: contents entry is followed immediately by another title and the running
#: headers come after the real start and so yield shorter spans.
#:
#: Titles must sit on their own line after flattening, optionally followed by a
#: page number, which is what makes them headings rather than prose.
SECTION_TITLE_SOURCES: tuple[tuple[str, str], ...] = (
    ("item1", r"business"),
    ("item1a", r"risk\s+factors"),
    ("item1b", r"unresolved\s+staff\s+comments"),
    ("item1c", r"cybersecurity"),
    ("item2", r"properties"),
    ("item3", r"legal\s+proceedings"),
    ("item4", r"mine\s+safety\s+disclosures"),
    ("item5", r"market\s+for\s+(?:the\s+)?registrant[\u2019']?s?\s+common\s+(?:equity|stock)"),
    ("item6", r"selected\s+financial\s+data"),
    ("item7", r"management[\u2019']?s?\s+discussion\s+and\s+analysis"),
    ("item7a", r"quantitative\s+and\s+qualitative\s+disclosures"),
    ("item8", r"financial\s+statements\s+and\s+supplementary\s+data"),
    ("item9", r"changes\s+in\s+and\s+disagreements\s+with\s+accountants"),
    ("item9a", r"controls\s+and\s+procedures"),
    ("item9b", r"other\s+information"),
    ("item10", r"directors,?\s+executive\s+officers"),
    ("item11", r"executive\s+compensation"),
    ("item12", r"security\s+ownership"),
    ("item13", r"certain\s+relationships\s+and\s+related"),
    ("item14", r"principal\s+account(?:ant|ing)\s+fees"),
    ("item15", r"exhibits"),
    # Not an Item in its own right, but registrants that reorganise the body
    # place it as a section head immediately after Risk Factors, which makes it
    # a useful boundary. Intel does exactly this, on page 52.
    ("exec_officers", r"information\s+about\s+our\s+executive\s+officers"),
)


def _title_pattern(body: str) -> re.Pattern[str]:
    r"""A bare section title occupying its own line, with an optional page number.

    The trailing ``\d{0,4}`` is what admits a running page header
    ("Risk Factors 38") while still rejecting a contents row, because a
    contents row is followed by the next title on the same line rather than by
    a newline.
    """
    return re.compile(
        rf"(?:^|\n)[ \t]*{body}[ \t]*:?[ \t]*\d{{0,4}}[ \t]*(?=\n|$)",
        re.IGNORECASE,
    )


SECTION_TITLE_PATTERNS: dict[str, re.Pattern[str]] = {
    key: _title_pattern(body) for key, body in SECTION_TITLE_SOURCES
}


def foreign_titles_in(body: str, own: str) -> list[str]:
    """Section keys, other than ``own``, whose bare title heads a line in ``body``."""
    found = []
    for key, pattern in SECTION_TITLE_PATTERNS.items():
        if key == own:
            continue
        if pattern.search(body):
            found.append(key)
    return sorted(found)


#: Any ``Item <n>`` heading, capturing the item number. Used to ask what a
#: candidate span contains, which is how a table-of-contents capture is told
#: apart from a correct span (see the module docstring).
ITEM_ANY = re.compile(r"(?:^|\n)\s*item\s*(\d{1,2}[A-C]?)(?![0-9A-Za-z])", re.IGNORECASE)


def foreign_items_in(body: str, own: Sequence[str]) -> list[str]:
    """Item numbers appearing in ``body`` that are not the section's own.

    Matching uses the same line-anchored pattern as heading detection, so a
    mid-sentence cross-reference ("as discussed in Item 1A") does not count --
    only something that occupies the start of a line, as a real heading does
    after block flattening.
    """
    own_upper = {item.upper() for item in own}
    seen = {m.group(1).upper() for m in ITEM_ANY.finditer(body)}
    return sorted(seen - own_upper)


@dataclass
class ExtractedSection:
    key: str
    title: str
    text: str
    start_offset: int
    end_offset: int
    n_candidates: int
    method: str
    #: Foreign item headings inside the chosen span. Empty for a clean span.
    #: Non-empty only when every candidate was dirty and the fallback fired.
    foreign_items: list[str] = field(default_factory=list)

    @property
    def char_len(self) -> int:
        return len(self.text)

    @property
    def clean(self) -> bool:
        return not self.foreign_items


def extract_section(text: str, key: str) -> ExtractedSection | None:
    """Extract one section, choosing the longest span that stays inside itself.

    Candidate spans are scored in two tiers. A span containing no heading for a
    different item is *clean*; among clean spans the longest wins. Only if every
    candidate is dirty does the longest overall win, and the result then carries
    ``method='longest_span_fallback'`` plus the offending item numbers so the
    ingestion report can show it.

    Returns None when the chosen span does not clear ``MIN_SECTION_CHARS``,
    which the caller reports as a miss rather than storing a tiny bogus section.
    """
    spec = SECTION_SPECS.get(key)
    if spec is None:
        raise ValueError(f"unknown section {key!r}; expected one of {sorted(SECTION_SPECS)}")

    starts: list[int] = []
    for item in spec["start"]:
        starts.extend(m.end() for m in _item_pattern(item).finditer(text))
    if not starts:
        return None

    ends: list[int] = []
    for item in spec["end"]:
        ends.extend(m.start() for m in _item_pattern(item).finditer(text))

    @dataclass
    class _Candidate:
        start: int
        end: int
        foreign: list[str]

        @property
        def length(self) -> int:
            return self.end - self.start

    def select(starts_: list[int], ends_: list[int], foreign_of) -> tuple | None:
        """Two-tier longest-span selection. Shared by both anchor strategies.

        Prefer the longest span containing no foreign heading; fall back to the
        longest overall and say so. The title-anchored path below reuses this
        unchanged, which is the whole reason it needs no new selection rule.
        """
        cands: list[_Candidate] = []
        for start in sorted(set(starts_)):
            after = [e for e in ends_ if e > start]
            end = min(after) if after else len(text)
            if end <= start:
                continue
            cands.append(_Candidate(start, end, foreign_of(text[start:end])))
        if not cands:
            return None
        clean = [c for c in cands if not c.foreign]
        if clean:
            return max(clean, key=lambda c: c.length), "clean", len(cands)
        # Every candidate crosses into another section. Keep the old behaviour
        # so a strange filing still yields text, but mark it so it is not
        # mistaken for a confident extraction.
        return max(cands, key=lambda c: c.length), "fallback", len(cands)

    chosen = method = n_cands = None
    picked = select(starts, ends, lambda body: foreign_items_in(body, spec["start"]))
    if picked is not None:
        chosen, tier, n_cands = picked
        body = text[chosen.start:chosen.end].strip()
        if len(body) >= MIN_SECTION_CHARS:
            method = ("longest_clean_span" if tier == "clean"
                      else "longest_span_fallback")
        else:
            chosen = None  # too short; fall through to the title anchor

    if chosen is None:
        # ------------------------------------------------- title anchor
        # Only reached when the Item-anchored path found nothing usable, so no
        # filing that currently succeeds can be affected by this branch. For a
        # registrant that organises the body by topic and keeps a
        # cross-reference index at the back, this is the only way in.
        title_pattern = SECTION_TITLE_PATTERNS.get(key)
        if title_pattern is None:
            return None
        title_starts = [m.end() for m in title_pattern.finditer(text)]
        if not title_starts:
            return None
        title_ends = [
            m.start()
            for other, pattern in SECTION_TITLE_PATTERNS.items()
            if other != key
            for m in pattern.finditer(text)
        ]
        picked = select(title_starts, title_ends, lambda body: foreign_titles_in(body, key))
        if picked is None:
            return None
        chosen, tier, n_cands = picked
        method = ("title_anchored_clean" if tier == "clean"
                  else "title_anchored_fallback")

    body = text[chosen.start:chosen.end].strip()
    if len(body) < MIN_SECTION_CHARS:
        return None

    return ExtractedSection(
        key=key,
        title=spec["title"],
        text=body,
        start_offset=chosen.start,
        end_offset=chosen.end,
        n_candidates=n_cands,
        method=method,
        foreign_items=list(chosen.foreign),
    )


def _miss_reason(text: str, key: str) -> str:
    """Say which anchor strategies found a heading, and which found a span.

    Both strategies are tried, so "missed" now has four distinguishable causes
    with four different fixes. At one filer the distinction is interesting; at a
    hundred it is the difference between a characterised failure mode and a
    number nobody can act on.
    """
    spec = SECTION_SPECS[key]
    has_item = any(_item_pattern(item).search(text) for item in spec["start"])
    title_pattern = SECTION_TITLE_PATTERNS.get(key)
    n_titles = len(title_pattern.findall(text)) if title_pattern else 0

    if not has_item and not n_titles:
        return ("neither an Item heading nor a bare section title was found; "
                "the section is absent, or the prose lives in a separate file")
    if has_item and not n_titles:
        return ("Item heading found but every span was below the minimum length, "
                "and no bare section title to fall back on; likely incorporated "
                "by reference to an exhibit")
    if not has_item and n_titles:
        return (f"no Item heading, and the {n_titles} bare title occurrence(s) "
                f"yielded no span over the minimum; the body may be organised "
                f"differently than the title list expects")
    return (f"Item heading found but spans were below the minimum, and the "
            f"{n_titles} bare title occurrence(s) did not yield a longer one; "
            f"likely incorporated by reference")


def extract_sections(
    raw_html: bytes | str, keys: tuple[str, ...] = ("item1a", "item7")
) -> dict[str, Any]:
    """Extract the requested sections from filing HTML.

    Returns both the hits and a diagnostic block, because a filing where
    extraction failed is information the ingestion report needs, not an exception.
    """
    text, parser, parser_error = flatten_html(raw_html)
    found: dict[str, ExtractedSection] = {}
    misses: dict[str, str] = {}

    for key in keys:
        section = extract_section(text, key)
        if section is None:
            misses[key] = _miss_reason(text, key)
        else:
            found[key] = section

    return {
        "text_chars": len(text),
        "sections": found,
        "misses": misses,
        "ok": sorted(found),
        # Which flattener ran. Reported because the regex fallback used to fire
        # on every real filing without anyone noticing: it decodes no entities
        # and skips the block-boundary treatment, so its output is degraded but
        # not obviously broken.
        "parser": parser,
        "parser_error": parser_error,
    }


def section_report(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate extraction outcomes across filings, for the ingestion report."""
    total = len(results)
    parsers: dict[str, int] = {}
    parser_errors: dict[str, int] = {}
    for result in results:
        name = str(result.get("parser") or "unknown")
        parsers[name] = parsers.get(name, 0) + 1
        err = result.get("parser_error")
        if err:
            parser_errors[str(err)] = parser_errors.get(str(err), 0) + 1
    per_key: dict[str, dict[str, Any]] = {}
    for key in SECTION_SPECS:
        hits = [r for r in results if key in r.get("sections", {})]
        lengths = [r["sections"][key].char_len for r in hits]
        sections = [r["sections"][key] for r in hits]
        methods: dict[str, int] = {}
        for section in sections:
            methods[section.method] = methods.get(section.method, 0) + 1
        dirty = [s for s in sections if s.foreign_items]
        per_key[key] = {
            "extracted": len(hits),
            "missed": total - len(hits),
            "hit_rate": round(len(hits) / total, 4) if total else 0.0,
            "median_chars": int(sorted(lengths)[len(lengths) // 2]) if lengths else 0,
            "min_chars": min(lengths) if lengths else 0,
            "max_chars": max(lengths) if lengths else 0,
            # Which selection rule fired. Any count under
            # `longest_span_fallback` means a filing where every candidate span
            # crossed into another item, and those extractions are suspect.
            "methods": methods,
            "n_with_foreign_items": len(dirty),
            "foreign_items_seen": sorted(
                {item for s in dirty for item in s.foreign_items}
            ),
            "miss_reasons": {
                reason: sum(
                    1 for r in results if r.get("misses", {}).get(key) == reason
                )
                for reason in {
                    r.get("misses", {}).get(key)
                    for r in results
                    if key in r.get("misses", {})
                }
            },
        }
    return {
        "n_filings": total,
        # Any count under regex_fallback means those filings were flattened by
        # the degraded path. Not an error, but not the measurement anyone thinks
        # they are reading either.
        "parsers": parsers,
        "parser_errors": parser_errors,
        "sections": per_key,
    }

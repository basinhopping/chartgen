"""Regression tests for the table-of-contents trap in section extraction.

The failure these pin down is silent: the extractor returns a long section that
clears every length check, the ingest reports success, and Risk Factors begins
with the contents table and the whole Business section. Nothing downstream can
tell. So the test asserts on exact character counts rather than "looks about
right", because an off-by-a-section span is exactly what "about right" hides.

Three structures, and all three matter:

``toc_ends_match``    contents page lists the end markers too, so the naive
                      longest-span rule already worked. Guards against a fix
                      that breaks the easy case.
``toc_abridged``      contents page lists ``Item 1A`` but not ``1B``/``1C``/
                      ``2``, so the nearest end marker after the contents entry
                      is the body's. The contents span is then *longer* than the
                      correct one. This is the bug.
``running_headers``   the body heading repeats on every page. Any fix phrased as
                      "reject spans containing another Item 1A" truncates this
                      section to its final fragment, so this is the test that
                      punishes over-correction.

The fixtures are built here rather than checked in as HTML so the structural
property under test is readable instead of buried in 60KB of markup.
"""

from __future__ import annotations

from chartgen.ingest.sections import (
    flatten_html,
    MIN_SECTION_CHARS,
    extract_section,
    extract_sections,
    foreign_items_in,
    html_to_text,
    section_report,
)

RISK = (
    "Our business is subject to numerous risks. Supply chain concentration in a "
    "small number of contract manufacturers located primarily in Asia could "
    "materially harm our results if those relationships were disrupted. "
)
BUSINESS = (
    "We design, manufacture and market smartphones, personal computers and "
    "wearables, and sell related services through direct and indirect channels. "
)
MDA = (
    "Total net sales increased during the period, driven by higher Services "
    "revenue and partially offset by lower hardware volumes. "
)


def _paras(text: str, times: int) -> str:
    return "\n".join(f"<p>{text}</p>" for _ in range(times))


def _numbered(num: str, title: str, page: int) -> str:
    return f"<tr><td>Item {num}.</td><td>{title}</td><td>{page}</td></tr>"


def _title_only(title: str, page: int) -> str:
    """A contents row with no item number, so no heading pattern can match it."""
    return f"<tr><td>{title}</td><td>{page}</td></tr>"


def _body() -> str:
    return f"""
<p>PART I</p>
<p><b>Item 1. Business</b></p>
{_paras(BUSINESS, 40)}
<p><b>Item 1A. Risk Factors</b></p>
{_paras(RISK, 120)}
<p><b>Item 1B. Unresolved Staff Comments</b></p>
<p>None.</p>
<p><b>Item 2. Properties</b></p>
<p>Our headquarters are located in Cupertino, California.</p>
<p>PART II</p>
<p><b>Item 7. Management's Discussion and Analysis of Financial Condition</b></p>
{_paras(MDA, 90)}
<p><b>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</b></p>
<p>Interest rate risk is managed centrally.</p>
<p><b>Item 8. Financial Statements and Supplementary Data</b></p>
<p>See the index to consolidated financial statements.</p>
"""


def filing_toc_ends_match() -> bytes:
    toc = (
        _numbered("1", "Business", 4)
        + _numbered("1A", "Risk Factors", 12)
        + _numbered("1B", "Unresolved Staff Comments", 30)
        + _numbered("2", "Properties", 31)
        + _numbered("7", "Management's Discussion and Analysis", 40)
        + _numbered("7A", "Quantitative and Qualitative Disclosures", 60)
        + _numbered("8", "Financial Statements", 61)
    )
    return f"<html><body><table>{toc}</table>{_body()}</body></html>".encode()


def filing_toc_abridged() -> bytes:
    toc = (
        _numbered("1", "Business", 4)
        + _numbered("1A", "Risk Factors", 12)
        + _title_only("Unresolved Staff Comments", 30)
        + _title_only("Properties", 31)
        + _numbered("7", "Management's Discussion and Analysis", 40)
        + _title_only("Quantitative and Qualitative Disclosures", 60)
        + _title_only("Financial Statements", 61)
    )
    return f"<html><body><table>{toc}</table>{_body()}</body></html>".encode()


def filing_running_headers() -> bytes:
    toc = _numbered("1A", "Risk Factors", 12) + _numbered(
        "1B", "Unresolved Staff Comments", 30
    )
    return (
        f"<html><body><table>{toc}</table>"
        f"<p><b>Item 1A. Risk Factors</b></p>{_paras(RISK, 60)}"
        f"<p>Item 1A. Risk Factors (continued)</p>{_paras(RISK, 60)}"
        f"<p>Item 1A. Risk Factors (continued)</p>{_paras(RISK, 60)}"
        f"<p><b>Item 1B. Unresolved Staff Comments</b></p><p>None.</p>"
        f"</body></html>"
    ).encode()


# ---------------------------------------------------------------------------
# the contents-page trap
# ---------------------------------------------------------------------------
def _assert_body_not_contents(raw: bytes) -> None:
    """The extracted section starts at the body heading, not the contents entry.

    Asserted on content rather than length alone: a contents capture begins with
    the page number that follows "Risk Factors" in the table and the titles of
    the items below it, so the first characters of the section are the tell.
    """
    extracted = extract_sections(raw)
    for key in ("item1a", "item7"):
        section = extracted["sections"].get(key)
        assert section is not None, f"{key} not extracted at all"
        assert section.method == "longest_clean_span"
        assert section.foreign_items == []
        assert "Unresolved Staff Comments" not in section.text[:400]
        assert "Properties" not in section.text[:400]


def test_section_body_not_contents_page_when_contents_lists_end_markers():
    _assert_body_not_contents(filing_toc_ends_match())


def test_section_body_not_contents_page_when_contents_is_abridged():
    _assert_body_not_contents(filing_toc_abridged())


def test_abridged_contents_yields_same_span_as_healthy_contents():
    """Whether the contents page lists end markers must not change the result.

    This is the actual invariant. The two filings have identical bodies, so a
    correct extractor returns byte-identical sections; the naive longest-span
    rule returned 43,914 characters for the abridged one against 36,611 for the
    healthy one, and that 7,303-character difference was the contents table plus
    the whole Business section.
    """
    healthy = extract_sections(filing_toc_ends_match())["sections"]
    abridged = extract_sections(filing_toc_abridged())["sections"]
    assert set(healthy) == set(abridged) == {"item1a", "item7"}
    for key in healthy:
        assert abridged[key].text == healthy[key].text, (
            f"{key}: abridged contents changed the extracted span "
            f"({abridged[key].char_len} vs {healthy[key].char_len} chars)"
        )


def test_business_section_text_never_lands_in_risk_factors():
    """Item 1 prose inside Item 1A is the concrete harm the span bug caused."""
    section = extract_sections(filing_toc_abridged())["sections"]["item1a"]
    assert BUSINESS.strip() not in section.text
    assert RISK.strip() in section.text


# ---------------------------------------------------------------------------
# the over-correction guard
# ---------------------------------------------------------------------------
def test_running_page_headers_do_not_truncate_the_section():
    """A heading repeating mid-section must not end the span.

    Filings print the item heading as a running header on every page. A fix that
    rejected any span containing another copy of its own heading would return
    only the final fragment here, which is a third of the section.
    """
    section = extract_sections(filing_running_headers())["sections"]["item1a"]
    assert section.method == "longest_clean_span"
    # The fixture is three blocks of 60 paragraphs. All 180 must survive;
    # truncating at the first running header would leave 60.
    assert section.text.count(RISK.strip()) == 180
    # And stated as a length, relative to the fragment it would truncate to,
    # so the bound means something rather than being a round number.
    assert section.char_len > 2.5 * (60 * len(RISK))


# ---------------------------------------------------------------------------
# the helper, and the fallback branch
# ---------------------------------------------------------------------------
def test_foreign_items_ignores_mid_sentence_cross_references():
    """Prose references must not count as headings, or clean spans go extinct.

    MD&A routinely says "incorporated by reference to Item 8". Those sit
    mid-line, and the heading pattern is line-anchored, so they are invisible to
    the check. A heading on its own line is not.
    """
    prose = "Revenue grew. See Item 8 and Item 1A for further discussion."
    assert foreign_items_in(prose, ["7"]) == []
    heading = "Revenue grew.\nItem 8. Financial Statements\nSee the index."
    assert foreign_items_in(heading, ["7"]) == ["8"]
    # Its own heading is not foreign to itself, repeated or not.
    assert foreign_items_in("\nItem 7. MD&A\ntext\nItem 7. MD&A\nmore", ["7"]) == []


def test_fallback_is_reported_not_hidden():
    """When every candidate span is dirty, say so rather than look confident.

    Built by giving the document no end marker at all, so the only span runs to
    the end of the text and necessarily swallows later items.
    """
    html = (
        "<html><body>"
        "<p><b>Item 1A. Risk Factors</b></p>" + _paras(RISK, 60) +
        "<p><b>Item 3. Legal Proceedings</b></p>" + _paras("We are party to various claims. ", 30) +
        "</body></html>"
    ).encode()
    section = extract_section(html_to_text(html), "item1a")
    assert section is not None
    assert section.method == "longest_span_fallback"
    assert section.foreign_items == ["3"]
    assert not section.clean

    report = section_report([{"sections": {"item1a": section}, "misses": {}}])
    entry = report["sections"]["item1a"]
    assert entry["methods"] == {"longest_span_fallback": 1}
    assert entry["n_with_foreign_items"] == 1
    assert entry["foreign_items_seen"] == ["3"]


def test_short_span_still_reported_as_a_miss():
    """The minimum-length guard survives the two-tier selection."""
    html = (
        "<html><body><table>"
        "<tr><td>Item 1A.</td><td>Risk Factors</td><td>12</td></tr>"
        "<tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>30</td></tr>"
        "</table></body></html>"
    ).encode()
    extracted = extract_sections(html)
    assert "item1a" not in extracted["sections"]
    assert "item1a" in extracted["misses"]
    assert extract_section(html_to_text(html), "item1a") is None
    assert MIN_SECTION_CHARS > 0


# ---------------------------------------------------------------------------
# the flattener: lxml must actually run on real filings
# ---------------------------------------------------------------------------
IXBRL_PREAMBLE = '<?xml version="1.0" encoding="UTF-8"?>\n'


def test_lxml_runs_on_a_document_with_an_xml_declaration():
    """Real iXBRL filings open with an XML declaration, and lxml refuses a str.

    ``lxml.html.fromstring`` raises ValueError on a ``str`` carrying an encoding
    declaration. The flattener used to decode bytes to ``str`` and then hand the
    ``str`` to lxml, so the parse raised on every real SEC filing, the bare
    except swallowed it, and the regex fallback ran always. The bug was
    invisible because the fallback still produced plausible text.
    """
    raw = (IXBRL_PREAMBLE + "<html><body><p>Risk&#160;Factors</p>"
           "<p>Our business.</p></body></html>").encode()
    text, parser, error = flatten_html(raw)
    assert parser == "lxml", f"fell back to the regex path: {error}"
    assert error == ""


def test_entities_are_decoded_not_stored_literally():
    """``&#160;`` surviving into the text was the symptom that exposed the above.

    It matters beyond tidiness: entity noise is embedded along with the prose
    and shown to the reader in retrieved passages.
    """
    raw = (IXBRL_PREAMBLE + "<html><body><p>Risk&#160;Factors&#8212;2024"
           "</p></body></html>").encode()
    text, parser, _ = flatten_html(raw)
    assert "&#160;" not in text
    assert "&#8212;" not in text
    assert "Risk Factors" in text


def test_the_fallback_also_decodes_entities():
    """If the fallback ever does fire, it must not reintroduce the symptom."""
    import chartgen.ingest.sections as mod

    broken = "<html><body><p>Risk&#160;Factors</p></body></html>"

    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def deny_lxml(name, *args, **kwargs):
        if name.startswith("lxml"):
            raise ImportError("lxml unavailable for this test")
        return real_import(name, *args, **kwargs)

    import builtins

    builtins.__import__ = deny_lxml
    try:
        text, parser, error = mod.flatten_html(broken)
    finally:
        builtins.__import__ = real_import

    assert parser == "regex_fallback"
    assert "lxml" in error
    assert "&#160;" not in text
    assert "Risk Factors" in text


def test_block_boundaries_prevent_word_gluing():
    """The reason the lxml path exists at all.

    text_content() with no separator yields "Risk FactorsOur business", which
    makes both words unretrievable. This ran on no real filing until the
    bytes/str fix, so it is worth an explicit assertion.
    """
    raw = (IXBRL_PREAMBLE + "<html><body><p>Risk Factors</p>"
           "<p>Our business depends on suppliers.</p></body></html>").encode()
    text, parser, _ = flatten_html(raw)
    assert parser == "lxml"
    assert "FactorsOur" not in text
    assert "Risk Factors" in text
    assert "Our business" in text


def test_parser_is_reported_by_extract_sections_and_the_aggregate():
    raw = (IXBRL_PREAMBLE + "<html><body><table>"
           + _numbered("1A", "Risk Factors", 12)
           + _numbered("1B", "Unresolved Staff Comments", 30)
           + "</table>"
           + f"<p><b>Item 1A. Risk Factors</b></p>{_paras(RISK, 60)}"
           + "<p><b>Item 1B. Unresolved Staff Comments</b></p><p>None.</p>"
           + "</body></html>").encode()
    extracted = extract_sections(raw)
    assert extracted["parser"] == "lxml"
    assert extracted["parser_error"] == ""

    report = section_report([extracted])
    assert report["parsers"] == {"lxml": 1}
    assert report["parser_errors"] == {}

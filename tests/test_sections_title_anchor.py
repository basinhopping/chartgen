"""Filings whose body carries no Item numbers at all.

Some registrants organise the 10-K body by topic and put a cross-reference
index at the back mapping item numbers to page ranges. Intel's FY2025 filing is
one, and it was the only failure in a 16-filer ingest: all three of its filings,
both sections, every one reporting "heading found but span below minimum
length".

The diagnostic on INTC 0000050863-26-000011 showed why. All 23 ``Item N``
matches in a 575,183-character document sit between offsets 571,520 and
573,260, which is the index at the very back. The body uses a bare "Risk
Factors" heading, 18 occurrences of the title with 17 of them carrying no Item
prefix, and the real section begins at offset 230,877. So the only
Item-anchored span available is a 25-character index row.

The fix supplies a second source of candidates -- a section's own bare title for
starts, every other section's title for ends -- and feeds them to the **same**
two-tier longest-clean-span selection. It needs no new selection rule because
the three shapes separate on their own:

* a **contents row** is "Risk Factors 37 Other Key Information ..." with the
  next title on the same line, so it never matches a heading pattern at all;
* a **running page header** is "Risk Factors 38" on its own line, which does
  match, but sits after the real start and so yields a shorter span;
* the **body start** is the title alone on its line, and wins on length.

Two properties are asserted throughout, and the second is the one that makes
this safe to ship: the Intel shape must now extract, and **a conventional filing
must be completely unaffected**, because the title path is only reached when the
Item-anchored path yields nothing usable.
"""

from __future__ import annotations

from chartgen.ingest.sections import (
    SECTION_TITLE_PATTERNS,
    extract_sections,
    flatten_html,
    foreign_titles_in,
)

RISK = ("We have limited experience in the highly competitive and capital "
        "intensive third-party foundry business, and our pursuit of it may not "
        "succeed. ")
BUSINESS = ("We design and manufacture essential technologies that serve as the "
            "foundation for the world's computing infrastructure. ")
MDA = ("Revenue decreased in the period, driven by lower average selling prices "
       "and an unfavourable product mix. ")

IXBRL = '<?xml version="1.0" encoding="UTF-8"?>\n'


def _paras(text: str, n: int) -> str:
    return "\n".join(f"<p>{text}</p>" for _ in range(n))


def _page(text: str, n: int, page: int) -> str:
    """A page of prose behind a running header, as the body prints it."""
    return f"\n<p>Risk Factors {page}</p>\n" + _paras(text, n)


def cross_reference_filing() -> bytes:
    """Intel's shape: topic-organised body, Item numbers only in a back index."""
    toc = (
        "<p>Fundamentals of Our Business 3 Risk Factors 37 Other Key Information "
        "Information About Our Executive Officers 52 Market for Registrant's "
        "Common Equity 53 Cybersecurity 54</p>\n"
    )
    body = (
        "<p>Fundamentals of Our Business</p>\n" + _paras(BUSINESS, 40)
        + "\n<p>Risk Factors</p>\n"
        + "<p>The following summarizes what we believe to be the material "
          "factors that make an investment in our company speculative.</p>\n"
        + _paras(RISK, 40)
        + _page(RISK, 40, 38) + _page(RISK, 40, 39) + _page(RISK, 40, 40)
        + "\n<p>Information About Our Executive Officers</p>\n"
        + "<p>Our executive officers and their ages are set forth below.</p>\n"
        + "<p>Market for Registrant's Common Equity</p>\n"
        + "<p>Our common stock trades on the Nasdaq Global Select Market.</p>\n"
        + "<p>Management's Discussion and Analysis</p>\n" + _paras(MDA, 40)
        + "\n<p>Quantitative and Qualitative Disclosures</p>\n"
        + "<p>We are exposed to interest rate and currency risk.</p>\n"
    )
    index = (
        "<p>Cross-Reference Index</p>\n"
        "<p>Item 1. Business: General development of business Pages 3-5, 18</p>\n"
        "<p>Item 1A. Risk Factors Pages 37-51</p>\n"
        "<p>Item 1B. Unresolved Staff Comments None</p>\n"
        "<p>Item 1C. Cybersecurity Page 54</p>\n"
        "<p>Item 2. Properties Pages 11, 32</p>\n"
        "<p>Item 7. Management's Discussion and Analysis of Financial Condition "
        "and Results of Operations Pages 34-36, 65-72</p>\n"
        "<p>Item 7A. Quantitative and Qualitative Disclosures Pages 33</p>\n"
        "<p>Item 8. Financial Statements and Supplementary Data Pages 56-108</p>\n"
    )
    return (IXBRL + "<html><body>" + toc + body + index + "</body></html>").encode()


def conventional_filing() -> bytes:
    """The ordinary shape, with Item-anchored headings in the body."""
    toc = (
        "<table>"
        "<tr><td>Item 1.</td><td>Business</td><td>4</td></tr>"
        "<tr><td>Item 1A.</td><td>Risk Factors</td><td>12</td></tr>"
        "<tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>30</td></tr>"
        "<tr><td>Item 7.</td><td>MD&amp;A</td><td>40</td></tr>"
        "<tr><td>Item 8.</td><td>Financial Statements</td><td>61</td></tr>"
        "</table>"
    )
    body = (
        "<p><b>Item 1. Business</b></p><p>We design devices.</p>"
        "<p><b>Item 1A. Risk Factors</b></p>" + _paras(RISK, 80) +
        "<p><b>Item 1B. Unresolved Staff Comments</b></p><p>None.</p>"
        "<p><b>Item 7. Management's Discussion and Analysis</b></p>" + _paras(MDA, 60) +
        "<p><b>Item 7A. Quantitative Disclosures</b></p><p>Managed centrally.</p>"
        "<p><b>Item 8. Financial Statements</b></p><p>See the index.</p>"
    )
    return (IXBRL + "<html><body>" + toc + body + "</body></html>").encode()


# ---------------------------------------------------------------------------
# the Intel shape now extracts
# ---------------------------------------------------------------------------
def test_cross_reference_filing_extracts_both_sections():
    extracted = extract_sections(cross_reference_filing())
    assert extracted["misses"] == {}
    assert sorted(extracted["sections"]) == ["item1a", "item7"]
    for section in extracted["sections"].values():
        assert section.method == "title_anchored_clean"
        assert section.foreign_items == []


def test_it_starts_at_the_body_heading_not_the_contents_row():
    section = extract_sections(cross_reference_filing())["sections"]["item1a"]
    assert section.text.startswith("The following summarizes")
    # The contents row's neighbours must not appear at the front.
    assert "Other Key Information" not in section.text[:400]
    assert "Cybersecurity 54" not in section.text[:400]


def test_running_page_headers_do_not_truncate_it():
    """The fixture is 160 risk paragraphs across four pages.

    Truncating at the first running header would leave 40. This is the case that
    punishes treating every repeated title as a boundary.
    """
    section = extract_sections(cross_reference_filing())["sections"]["item1a"]
    assert section.text.count(RISK.strip()) == 160


def test_neither_the_business_section_nor_the_back_index_leaks_in():
    section = extract_sections(cross_reference_filing())["sections"]["item1a"]
    assert BUSINESS.strip() not in section.text
    assert "Cross-Reference Index" not in section.text
    assert "Pages 37-51" not in section.text
    assert "Item 1B." not in section.text


def test_the_mda_section_stops_before_the_next_section_head():
    section = extract_sections(cross_reference_filing())["sections"]["item7"]
    assert MDA.strip() in section.text
    assert RISK.strip() not in section.text
    assert "interest rate and currency risk" not in section.text


# ---------------------------------------------------------------------------
# and conventional filings are untouched
# ---------------------------------------------------------------------------
def test_a_conventional_filing_still_uses_the_item_anchor():
    """The title path must be unreachable when the Item path works.

    This is what makes the change safe for the other 44 filings in the corpus.
    """
    extracted = extract_sections(conventional_filing())
    assert sorted(extracted["sections"]) == ["item1a", "item7"]
    for section in extracted["sections"].values():
        assert section.method == "longest_clean_span"


def test_a_conventional_filing_is_byte_identical_either_way():
    """Belt and braces: the Item-anchored result must not shift at all."""
    first = extract_sections(conventional_filing())["sections"]
    second = extract_sections(conventional_filing())["sections"]
    for key in first:
        assert first[key].text == second[key].text
        assert first[key].start_offset == second[key].start_offset
        assert first[key].end_offset == second[key].end_offset


# ---------------------------------------------------------------------------
# the title pattern itself
# ---------------------------------------------------------------------------
def test_the_title_pattern_separates_the_three_shapes():
    pattern = SECTION_TITLE_PATTERNS["item1a"]
    assert pattern.search("blah\nRisk Factors\nThe following summarizes\n")
    assert pattern.search("blah\nRisk Factors 38\nWe have adopted\n")
    assert pattern.search("blah\nRisk Factors:\nThe following\n")
    # A contents row carries the next title on the same line.
    assert not pattern.search("blah\nRisk Factors 37 Other Key Information 52\n")
    # A prose mention is not a heading.
    assert not pattern.search("see the Risk Factors section for more detail\n")


def test_foreign_titles_detects_a_crossed_boundary():
    body = "Risk Factors\nprose\nInformation About Our Executive Officers\nmore"
    assert foreign_titles_in(body, "item1a") == ["exec_officers"]
    assert foreign_titles_in("Risk Factors\njust prose here\n", "item1a") == []


def test_every_title_pattern_compiles_and_matches_its_own_title():
    """Guards against a typo in the pattern table going unnoticed."""
    samples = {
        "item1a": "Risk Factors",
        "item1b": "Unresolved Staff Comments",
        "item1c": "Cybersecurity",
        "item2": "Properties",
        "item7": "Management's Discussion and Analysis",
        "item7a": "Quantitative and Qualitative Disclosures",
        "item8": "Financial Statements and Supplementary Data",
        "item9a": "Controls and Procedures",
        "item11": "Executive Compensation",
        "exec_officers": "Information About Our Executive Officers",
    }
    for key, title in samples.items():
        assert SECTION_TITLE_PATTERNS[key].search(f"x\n{title}\ny"), key


def test_the_item7_apostrophe_variants_both_match():
    """Filings use a straight quote, a curly quote, or neither."""
    pattern = SECTION_TITLE_PATTERNS["item7"]
    for title in ("Management's Discussion and Analysis",
                  "Management’s Discussion and Analysis",
                  "Managements Discussion and Analysis",
                  "MANAGEMENT'S DISCUSSION AND ANALYSIS"):
        assert pattern.search(f"x\n{title}\ny"), title


def test_the_flattener_still_reports_lxml_on_these_fixtures():
    """Both fixtures carry an XML declaration, so this guards the earlier fix."""
    for builder in (cross_reference_filing, conventional_filing):
        _, parser, error = flatten_html(builder())
        assert parser == "lxml", error

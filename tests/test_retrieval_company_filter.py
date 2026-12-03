"""A question that names a company must retrieve that company's filing.

Found by the first retrieval probe against a 16-filer corpus, 2026-11-09. These
questions returned confident, plausible, wrong-company text:

| question | top 3 companies returned |
|---|---|
| How does Amazon describe labour relations? | NFLX, NFLX, NFLX (about AWS) |
| How does Intel describe manufacturing capacity? | AVGO, AVGO, QCOM |
| What does Cisco say about tariffs and trade policy? | QCOM, QCOM, QCOM |

The cause: ``infer_filters`` matched uppercase ticker symbols only. Its
company-name branch was a ``pass`` under a comment describing what it should do,
and the docstring claimed behaviour the code did not have.

**Why nothing caught it.** With one company ingested, an unfiltered vector
search returns that company's text because there is nothing else to return. The
smoke test passed, the demo looked right, and the bug needed a multi-company
corpus to become visible at all. The first ten-question probe exposed it
immediately.

The second half of the fix matters as much as the first: filtering to a company
with **no chunks** now returns nothing instead of another company's prose. Intel
has zero chunks, because its section extraction fails, so the honest answer to
an Intel question is an empty one. An empty answer is visibly empty. A confident
answer about Broadcom is not.
"""

from __future__ import annotations

from chartgen.specialists.retrieval_specialist import (
    build_company_index,
    company_match_keys,
    infer_filters,
)

#: Legal names exactly as EDGAR gives them for the 16 default filers.
CORPUS = [
    ("AAPL", "Apple Inc."),
    ("MSFT", "MICROSOFT CORP"),
    ("NVDA", "NVIDIA CORP"),
    ("GOOGL", "Alphabet Inc."),
    ("AMZN", "Amazon.com, Inc."),
    ("META", "Meta Platforms, Inc."),
    ("AVGO", "Broadcom Inc."),
    ("ORCL", "Oracle Corp"),
    ("CRM", "Salesforce, Inc."),
    ("AMD", "Advanced Micro Devices, Inc."),
    ("INTC", "Intel Corp"),
    ("CSCO", "Cisco Systems, Inc."),
    ("ADBE", "Adobe Inc."),
    ("QCOM", "QUALCOMM INC/DE"),
    ("TXN", "Texas Instruments Inc"),
    ("NFLX", "Netflix, Inc."),
]

INDEX = build_company_index(CORPUS)
KNOWN = {t for t, _ in CORPUS}


def tickers_for(question: str):
    return infer_filters(question, KNOWN, INDEX).get("tickers")


# ---------------------------------------------------------------------------
# the three observed wrong answers
# ---------------------------------------------------------------------------
def test_amazon_question_filters_to_amazon():
    """Returned three Netflix passages about AWS before the fix."""
    assert tickers_for("How does Amazon describe labour relations?") == ["AMZN"]


def test_intel_question_filters_to_intel():
    """Returned Broadcom and Qualcomm before the fix.

    Intel has no chunks in the corpus, so this filter yields an empty result.
    That is the point: empty is honest, Broadcom is not.
    """
    assert tickers_for("How does Intel describe manufacturing capacity?") == ["INTC"]


def test_cisco_question_filters_to_cisco():
    """Returned three Qualcomm passages before the fix."""
    assert tickers_for("What does Cisco say about tariffs and trade policy?") == ["CSCO"]


# ---------------------------------------------------------------------------
# the rest of the corpus, including the awkward legal names
# ---------------------------------------------------------------------------
def test_every_corpus_company_is_matched_by_its_common_name():
    expected = {
        "Apple": "AAPL", "Microsoft": "MSFT", "Nvidia": "NVDA",
        "Alphabet": "GOOGL", "Amazon": "AMZN", "Meta": "META",
        "Broadcom": "AVGO", "Oracle": "ORCL", "Salesforce": "CRM",
        "Intel": "INTC", "Cisco": "CSCO", "Adobe": "ADBE",
        "Qualcomm": "QCOM", "Netflix": "NFLX",
        "Texas Instruments": "TXN", "Advanced Micro Devices": "AMD",
    }
    for name, ticker in expected.items():
        assert tickers_for(f"What does {name} say about competition?") == [ticker], name


def test_names_absent_from_the_legal_name_are_aliased():
    """Nobody writes "Alphabet" when they mean Google."""
    assert tickers_for("What does Google say about antitrust?") == ["GOOGL"]
    assert tickers_for("What does Facebook say about advertising?") == ["META"]


def test_dotcom_and_descriptor_suffixes_are_stripped():
    assert company_match_keys("Amazon.com, Inc.") == ["amazon.com", "amazon"]
    assert company_match_keys("Meta Platforms, Inc.") == ["meta platforms", "meta"]
    assert company_match_keys("Cisco Systems, Inc.") == ["cisco systems", "cisco"]
    assert company_match_keys("Apple Inc.") == ["apple"]
    assert company_match_keys("QUALCOMM INC/DE") == ["qualcomm"]


# ---------------------------------------------------------------------------
# and it must not fire wrongly, which was the original design concern
# ---------------------------------------------------------------------------
def test_a_name_is_not_shortened_to_an_ambiguous_word():
    """"Texas Instruments" must not become "texas", nor AMD "advanced".

    Both words appear in filing prose for unrelated reasons, and a filter that
    fires wrongly removes the only passages that could answer the question.
    """
    keys = set(INDEX)
    assert "texas" not in keys
    assert "advanced" not in keys
    assert "instruments" not in keys
    assert "devices" not in keys


def test_matching_is_on_word_boundaries():
    """"Meta" must not match "metadata", nor "Intel" match "intelligence"."""
    assert tickers_for("How is metadata handled in these filings?") is None
    assert tickers_for("What do they say about artificial intelligence?") is None


def test_no_company_named_means_no_company_filter():
    assert tickers_for("What do these filings say about inflation?") is None
    assert tickers_for("Which risks are most commonly disclosed?") is None


def test_a_company_outside_the_corpus_is_not_matched():
    """The index is built from the corpus, so Tesla is unknown here."""
    assert tickers_for("What does Tesla say about production targets?") is None


def test_several_named_companies_all_filter():
    assert tickers_for("Compare Apple and Microsoft on supply chain risk") == [
        "AAPL", "MSFT"]


# ---------------------------------------------------------------------------
# the pre-existing ticker path must keep working
# ---------------------------------------------------------------------------
def test_an_uppercase_ticker_symbol_still_wins():
    filters = infer_filters("What was AAPL revenue in 2024?", KNOWN, INDEX)
    assert filters["tickers"] == ["AAPL"]
    assert filters["ticker_match"] == "ticker_symbol"
    assert filters["fiscal_year"] == 2024


def test_the_match_route_is_recorded():
    """Which path fired is worth knowing when a filter surprises someone."""
    assert infer_filters("What does Apple say?", KNOWN, INDEX)["ticker_match"] == (
        "company_name")


def test_ticker_stopwords_are_still_excluded():
    """A corpus containing "IT" or "AI" as a ticker must not match the words."""
    known = KNOWN | {"IT", "AI"}
    index = build_company_index(CORPUS)
    assert tickers_for("What do they say about IT spending and AI?") is None
    assert infer_filters(
        "What do they say about IT spending and AI?", known, index
    ).get("tickers") is None


def test_section_and_year_inference_are_unchanged():
    filters = infer_filters(
        "What risk factors did Apple disclose in 2024?", KNOWN, INDEX)
    assert filters["tickers"] == ["AAPL"]
    assert filters["section"] == "item1a"
    assert filters["fiscal_year"] == 2024


def test_works_with_no_index_supplied():
    """Older callers passed only known_tickers; that must still behave."""
    assert infer_filters("What was AAPL revenue?", KNOWN).get("tickers") == ["AAPL"]
    assert infer_filters("What does Apple say?", KNOWN).get("tickers") is None

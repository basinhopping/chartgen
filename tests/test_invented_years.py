"""The one number in the sentence nothing was allowed to question.

WHAT THIS GUARDS. ``check_grounding`` exempted any bare four-digit year, on
the reasoning that a year is the period the question asked about rather than a
figure the narration is claiming. That reasoning holds right up until the
result set has no year in it.

Asked how Intel's net income had moved, the model wrote a query that built a
text label and dropped ``fiscal_year`` on the way:

    WITH intel_net_income_growth AS (SELECT ticker, metric, value, unit, ...)
    SELECT ticker, metric, value, unit, company_name,
           CONCAT('Net Income:', CAST(value AS TEXT)) AS description
    FROM intel_net_income_growth ORDER BY ticker, metric

Five real rows came back with no year on any of them, the chart put
``description`` on the x axis, and the narration read:

    "The net income of Intel decreased significantly from $19.9 billion in
     1986 to -$18.8 billion in 2011."

Both figures are real rows. Intel's 1986 and 2011 results are not in this
corpus and were never in the prompt. The sentence was reported grounded,
because the figures checked out and the years were exempt by rule.

So years are checked against the years actually available: those in the rows,
and those in the filing excerpts, since a hybrid answer quoting "during 2026"
out of an excerpt is quoting rather than inventing. With no years to check
against, the old exemption stands, because flagging every year in an empty
result set was the bug that put the exemption there.
"""

from __future__ import annotations

from chartgen.orchestrate.narrate import check_grounding


class _Passage:
    def __init__(self, content, fiscal_year=None):
        self.content = content
        self.fiscal_year = fiscal_year


INTEL = [
    {"ticker": "INTC", "metric": "net_income", "value": 19_868_000_000.0,
     "description": "Net Income:19868000000"},
    {"ticker": "INTC", "metric": "net_income", "value": -18_756_000_000.0,
     "description": "Net Income:-18756000000"},
]

APPLE = [
    {"ticker": "AAPL", "fiscal_year": 2023, "value": 383_285_000_000.0},
    {"ticker": "AAPL", "fiscal_year": 2026, "value": 478_800_000_000.0},
]


def test_the_intel_years_are_caught():
    grounded, flags = check_grounding(
        "The net income of Intel decreased significantly from $19.9 billion "
        "in 1986 to -$18.8 billion in 2011.", INTEL, {})
    assert not grounded
    assert any("1986" in f for f in flags)
    assert any("2011" in f for f in flags)


def test_real_years_are_not_flagged():
    grounded, flags = check_grounding(
        "Apple's revenue rose from $383.3B in 2023 to $478.8B in 2026.",
        APPLE, {})
    assert grounded, flags


def test_a_year_from_a_filing_excerpt_is_quoting_not_inventing():
    passages = [_Passage(
        "Services gross margin increased during 2021 compared to 2020.", 2026)]
    grounded, flags = check_grounding(
        "Apple's revenue rose from $383.3B in 2023 to $478.8B in 2026. The "
        "filing notes that services margin increased during 2021.",
        APPLE, {}, passages)
    assert grounded, flags


def test_with_no_years_anywhere_the_exemption_still_stands():
    # An empty result set used to flag the year in "no revenue in 2015",
    # which is the one number in that sentence that is certainly not invented.
    grounded, flags = check_grounding(
        "There is no figure for 2015 in this corpus.", [], {})
    assert grounded, flags


def test_a_year_inside_a_text_column_counts_as_available():
    rows = [{"label": "FY2024 total", "value": 1_000_000_000.0}]
    grounded, flags = check_grounding(
        "The FY2024 total was $1.0B.", rows, {})
    assert grounded, flags


def test_a_percentage_quoted_from_an_excerpt_is_allowed():
    # The hybrid route narrates passages beside rows. Without this, every
    # percentage lifted out of the MD&A came back flagged: asked about
    # NVIDIA's R&D the narration quoted 147%, 162% and 44% from the filing
    # and all three were reported as figures not present in the data.
    passages = [_Passage(
        "Compute & Networking revenue increased 162%, while Graphics revenue "
        "increased 44%. Total spending rose 147%.")]
    grounded, flags = check_grounding(
        "The filing reports Compute & Networking up 162%, Graphics up 44%, "
        "and total spending up 147%.", [], {}, passages)
    assert grounded, flags

"""Right digits, wrong scale word: the most damaging figure this can print.

WHAT THIS GUARDS. Intel's 2025 net income is -$267 million. The narration
wrote:

    "Intel's net income decreased significantly from $19.9 billion in 2021 to
     -$2.67 billion in 2025, marking a total decrease of $20.1 billion over
     the five-year period."

Wrong by a factor of ten, in the direction that makes the loss look ten times
worse. The clause after it, "$20.1 billion", is the arithmetic for -$267
million and is correct, so the sentence is internally consistent to anyone who
does not check, and the two figures are only reconcilable if the second one is
right.

The grounding lint caught it, which is not the same as the reader catching it:
the flag sits behind a disclosure and the sentence sits in the answer. The
digits are in the data and only the scale word is wrong, so the right figure is
known rather than guessed, and a known figure is written in.

The repair is deliberately narrow. Three significant digits must match exactly
one allowed value, and the two must differ by a clean power of ten. Anything
ambiguous stays flagged, because a wrong correction is worse than a visible
doubt.
"""

from __future__ import annotations

from chartgen.orchestrate.narrate import (
    allowed_figures,
    check_grounding,
    narrate_chart,
    repair_scale_slips,
    summarize_series,
)

INTEL = [
    {"ticker": "INTC", "fiscal_year": y, "value": v, "unit": "USD"}
    for y, v in [(2021, 19_868_000_000.0), (2022, 8_014_000_000.0),
                 (2023, 1_689_000_000.0), (2024, -18_756_000_000.0),
                 (2025, -267_000_000.0)]
]

SLIP = ("Intel's net income decreased significantly from $19.9 billion in 2021 "
        "to -$2.67 billion in 2025, marking a total decrease of $20.1 billion "
        "over the five-year period.")


def _allowed(rows):
    return allowed_figures(rows, summarize_series(
        rows, "fiscal_year", "value", ordered=True), ())[0]


def test_the_intel_slip_is_corrected():
    summary = summarize_series(INTEL, "fiscal_year", "value", ordered=True)
    _, flags = check_grounding(SLIP, INTEL, summary)
    assert flags == ["2.67 billion"]

    fixed, notes = repair_scale_slips(SLIP, flags, _allowed(INTEL))
    assert "-$267.0 million in 2025" in fixed
    assert "2.67 billion" not in fixed
    assert notes == ["2.67 billion corrected to 267.0 million (wrong scale)"]
    # And the corrected sentence passes the check that flagged the original.
    assert check_grounding(fixed, INTEL, summary)[0]


def test_the_correction_keeps_the_style_it_found():
    allowed = _allowed(INTEL)
    worded, _ = repair_scale_slips("a loss of $2.67 billion", ["2.67 billion"], allowed)
    assert worded == "a loss of $267.0 million"
    lettered, _ = repair_scale_slips("a loss of $2.67B", ["2.67B"], allowed)
    assert lettered == "a loss of $267.0M"


def test_an_ambiguous_slip_is_left_flagged():
    # Both 267M and 267B are in the data, so which one was meant is a guess,
    # and a wrong correction is worse than a visible doubt.
    rows = [
        {"ticker": "X", "fiscal_year": 2024, "value": 267_000_000.0},
        {"ticker": "X", "fiscal_year": 2025, "value": 267_000_000_000.0},
    ]
    allowed = allowed_figures(rows, {}, ())[0]
    fixed, notes = repair_scale_slips("about $2.67 billion", ["2.67 billion"], allowed)
    assert notes == []
    assert fixed == "about $2.67 billion"


def test_an_invented_figure_is_not_corrected_into_a_real_one():
    # 5.55B shares no digits with anything in the data. There is nothing to
    # correct it to, and inventing a correction would be worse than the flag.
    fixed, notes = repair_scale_slips(
        "about $5.55 billion", ["5.55 billion"], _allowed(INTEL))
    assert notes == []
    assert fixed == "about $5.55 billion"


def test_a_figure_off_by_something_other_than_ten_is_left_alone():
    rows = [{"ticker": "X", "fiscal_year": 2025, "value": 2_670_000_000.0}]
    allowed = allowed_figures(rows, {}, ())[0]
    # 2.67B vs 5.34B is not a scale slip, it is a different number.
    fixed, notes = repair_scale_slips("about $5.34 billion", ["5.34 billion"], allowed)
    assert notes == []
    assert fixed == "about $5.34 billion"


def test_a_clean_narration_is_untouched():
    text = ("Intel's net income fell from $19.9B in 2021 to -$267.0M in 2025.")
    summary = summarize_series(INTEL, "fiscal_year", "value", ordered=True)
    grounded, flags = check_grounding(text, INTEL, summary)
    assert grounded, flags
    assert repair_scale_slips(text, flags, _allowed(INTEL)) == (text, [])


class _Backend:
    name = "scripted"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def generate(self, system, user, max_new_tokens=0):
        self.prompts.append(user)
        return self.reply


def test_the_repair_runs_inside_the_narration_path():
    out = narrate_chart(_Backend(SLIP), "How has Intel's net income moved?",
                        INTEL, x="fiscal_year", y="value", unit="USD")
    assert "-$267.0 million" in out.text
    assert out.grounded
    # The correction is still reported, so it can be audited.
    assert any("wrong scale" in n for n in out.ungrounded_numbers)


# ------------------------------------------------- excerpts that went unused

class _Passage:
    def __init__(self, content, fiscal_year=2025):
        self.content = content
        self.fiscal_year = fiscal_year
        self.ticker = "MSFT"
        self.section = "Item 7"


EXCERPTS = [_Passage("The MD&A is intended to help the reader understand the "
                     "results of operations and financial condition.")]


def test_an_answer_that_ignores_its_excerpts_says_so():
    # Asked to "explain what the filing says about it", the answer described
    # the chart again and attributed nothing. Not a wrong statement, so not a
    # grounding failure, but half an answer to the question that was asked.
    reply = ("Microsoft's operating income rose from $83.4B in 2021 to "
             "$155.2B in 2025. The upward trend is evident throughout.")
    rows = [{"ticker": "MSFT", "fiscal_year": 2021, "value": 83_400_000_000.0},
            {"ticker": "MSFT", "fiscal_year": 2025, "value": 155_200_000_000.0}]
    out = narrate_chart(_Backend(reply), "q", rows, x="fiscal_year", y="value",
                        unit="USD", passages=EXCERPTS)
    assert any("reports none of them" in n for n in out.ungrounded_numbers)


def test_saying_the_excerpts_do_not_cover_it_counts_as_reporting_them():
    reply = ("Microsoft's operating income rose from $83.4B in 2021 to "
             "$155.2B in 2025. The filing does not address operating income "
             "in the excerpts retrieved.")
    rows = [{"ticker": "MSFT", "fiscal_year": 2021, "value": 83_400_000_000.0},
            {"ticker": "MSFT", "fiscal_year": 2025, "value": 155_200_000_000.0}]
    out = narrate_chart(_Backend(reply), "q", rows, x="fiscal_year", y="value",
                        unit="USD", passages=EXCERPTS)
    assert not any("reports none" in n for n in out.ungrounded_numbers)


def test_a_numeric_answer_with_no_excerpts_is_never_asked_for_attribution():
    rows = [{"ticker": "MSFT", "fiscal_year": 2021, "value": 83_400_000_000.0},
            {"ticker": "MSFT", "fiscal_year": 2025, "value": 155_200_000_000.0}]
    out = narrate_chart(_Backend("Operating income rose from $83.4B to $155.2B."),
                        "q", rows, x="fiscal_year", y="value", unit="USD")
    assert out.ungrounded_numbers == []

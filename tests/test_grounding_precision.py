"""The grounding lint must not flag figures the narrator computed itself.

A lint that cries wolf is worse than no lint, because it teaches you to ignore
the one case it exists to catch. The first real pipeline run against Apple's
FY2026 10-K reported ``grounded=False`` on a completely correct narration, and
the flagged figure was the net change -- a number the narrator read straight out
of the summary.

Two separate causes, both pinned here.

**Truncation against rounding.** ``_fmt`` rounds: 87,799,000,000 is written
"87.8B". The old comparison truncated the stored value to three significant
digits, giving "877" against the narration's "878". Every figure whose fourth
significant digit was 5 or more was affected, which is about half of them.

**Variable precision.** ``_fmt`` prints one decimal place on a scaled mantissa,
so the significant digits it emits depend on the mantissa: "8.4T" carries two,
"87.8B" three, "391.0B" four. No fixed-width digit comparison can be right for
all three at once.

The invariant the lint actually needs: **anything ``_fmt`` writes for a value in
the data must be accepted, and anything that differs at the precision it was
quoted to must be flagged.** Both halves are tested, because a fix that only
removes false positives can be had by accepting everything.
"""

from __future__ import annotations

import random

from chartgen.orchestrate.narrate import (
    _fmt,
    _parse_figure,
    _shown_significant_digits,
    check_grounding,
    narrate_chart,
    summarize_series,
)
from chartgen.llm.backend import StubBackend

#: Apple FY2024-FY2026 revenue, exactly as the SQL specialist returned it on
#: 2026-11-09. The change is 87,799,000,000, which formats as "87.8B".
APPLE_ROWS = [
    {"fiscal_year": 2024, "value": 391035000000.0, "unit": "USD"},
    {"fiscal_year": 2025, "value": 416161000000.0, "unit": "USD"},
    {"fiscal_year": 2026, "value": 478834000000.0, "unit": "USD"},
]


def _summary(rows=None):
    return summarize_series(rows or APPLE_ROWS, "fiscal_year", "value", ordered=True)


# ---------------------------------------------------------------------------
# the regression itself
# ---------------------------------------------------------------------------
def test_the_real_apple_narration_is_grounded():
    """The exact case from the first real run, end to end through narrate_chart."""
    narration = narrate_chart(
        StubBackend(), "What was Apple revenue by fiscal year?", APPLE_ROWS,
        x="fiscal_year", y="value", unit="USD", passages=[], ordered=True,
    )
    assert narration.grounded, narration.ungrounded_numbers
    assert narration.ungrounded_numbers == []
    # And the figure that used to be flagged really is in the text.
    assert "87.8B" in narration.text


def test_rounded_fourth_digit_is_accepted():
    """87,799,000,000 -> "87.8B". Truncation gave "877" and flagged it."""
    ok, flagged = check_grounding(
        "Net change over the period is 87.8B.", APPLE_ROWS, _summary())
    assert ok, flagged


def test_two_significant_digit_mantissa_is_accepted():
    """"8.4T" quotes two significant digits; a three-digit rule rejects it."""
    rows = [{"fiscal_year": 2024, "value": 8444218515406.06}]
    ok, flagged = check_grounding(
        "Total was 8.4T.", rows, summarize_series(rows, "fiscal_year", "value"))
    assert ok, flagged


def test_rounding_that_carries_into_a_new_decade_is_accepted():
    """9,962,578,393,539 formats as "10.0T", claiming a digit it lacks.

    This is why the lint compares the rendering as well as the value: at three
    significant digits 1.00e13 and 9.96e12 genuinely differ, and widening the
    numeric tolerance enough to cover it would also stop flagging a figure that
    is wrong in its last quoted digit.
    """
    rows = [{"fiscal_year": 2024, "value": 9962578393539.469}]
    ok, flagged = check_grounding(
        "Total was 10.0T.", rows, summarize_series(rows, "fiscal_year", "value"))
    assert ok, flagged


# ---------------------------------------------------------------------------
# and it still catches things
# ---------------------------------------------------------------------------
def test_an_invented_figure_is_still_flagged():
    ok, flagged = check_grounding(
        "Revenue reached 478.8B, with 57.2B from Services.",
        APPLE_ROWS, _summary())
    assert not ok
    assert flagged == ["57.2B"]


def test_a_figure_wrong_in_its_last_quoted_digit_is_still_flagged():
    """478.834B written as "478.9B" is wrong at the precision it claims.

    The case that any loosening of the comparison would break, so it is
    asserted separately from the general invented-figure test.
    """
    ok, flagged = check_grounding("Revenue reached 478.9B.", APPLE_ROWS, _summary())
    assert not ok
    assert flagged == ["478.9B"]

    ok, flagged = check_grounding("Net change was 87.9B.", APPLE_ROWS, _summary())
    assert not ok
    assert flagged == ["87.9B"]


def test_coarser_but_correct_roundings_are_accepted():
    """"391B" quotes three digits and is right at three digits."""
    ok, flagged = check_grounding(
        "Revenue moved from 391B to 479B.", APPLE_ROWS, _summary())
    assert ok, flagged


def test_the_full_unrounded_figure_is_accepted():
    ok, flagged = check_grounding(
        "Revenue of 391,035,000,000 USD.", APPLE_ROWS, _summary())
    assert ok, flagged


def test_derived_summary_figures_are_accepted():
    """The mean is computed, not invented."""
    ok, flagged = check_grounding("The mean was 428.7B.", APPLE_ROWS, _summary())
    assert ok, flagged


# ---------------------------------------------------------------------------
# the property that ties it together
# ---------------------------------------------------------------------------
def test_anything_fmt_writes_is_accepted_for_its_own_value():
    """The invariant. Sampled across the whole range the formatter handles.

    Deterministic seed so a failure is reproducible rather than a flake. The
    extra band near a power of ten is where ``_fmt``'s rounding carries, which
    is the case a uniform sample would almost always miss.
    """
    random.seed(0)
    values = [
        87799000000.0, 391035000000.0, 478834000000.0, 999600.0,
        1000.0, 1234.0, 8444218515406.06, 9962578393539.469,
    ]
    values += [random.uniform(1e3, 1e13) for _ in range(3000)]
    values += [random.uniform(9.95e11, 1e12) for _ in range(500)]
    values += [random.uniform(9.95e8, 1e9) for _ in range(500)]

    failures = []
    for value in values:
        rendered = _fmt(value)
        if _parse_figure(rendered) is None:
            continue
        rows = [{"fiscal_year": 2024, "value": value}]
        ok, flagged = check_grounding(
            f"The figure was {rendered}.", rows,
            summarize_series(rows, "fiscal_year", "value"),
        )
        if not ok:
            failures.append((value, rendered, flagged))
    assert not failures, f"{len(failures)} of {len(values)} false positives: {failures[:5]}"


def test_shown_significant_digits_counts_what_was_printed():
    assert _shown_significant_digits("8.4T") == 2
    assert _shown_significant_digits("87.8B") == 3
    assert _shown_significant_digits("391.0B") == 4
    assert _shown_significant_digits("391B") == 3
    assert _shown_significant_digits("1,234") == 4
    assert _shown_significant_digits("$0.5M") == 1

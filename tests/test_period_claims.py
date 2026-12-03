"""A total is not a rate, and a word can be wrong when every figure is right.

WHAT THIS GUARDS. ``check_grounding`` compares the figures in the narration
against the figures in the data. It cannot see a fault that is not in a figure.
Two of those got through in one run.

    "The revenue grew from $383.3 billion in 2023 to $478.8 billion in 2026 ...
     This represents a growth rate of approximately 24.93% per annum"

24.93% is the real total change across that window and matches ``pct_change``
exactly, so the number is grounded and the sentence is false: the three words
after it divide a three-year total by nothing and call the result an annual
rate.

    "NVIDIA's revenue surged ... showing a remarkable +254.45% growth during
     the five-year span"

Asked for 2023 to 2025. Three fiscal years. The error is in a word, there is no
figure to check it against, and it is the kind of thing a reader believes
because the rest of the sentence is correct.

So the span is checked against the periods actually present, the rate is
rejected outright (nothing in this system computes one), and a flagged
narration gets exactly one correction pass before the flag goes to the reader.
"""

from __future__ import annotations

from chartgen.orchestrate.narrate import (
    check_period_claims,
    narrate_chart,
)

APPLE = [
    {"fiscal_year": 2023, "value": 383_285_000_000.0},
    {"fiscal_year": 2024, "value": 391_035_000_000.0},
    {"fiscal_year": 2025, "value": 416_161_000_000.0},
    {"fiscal_year": 2026, "value": 478_800_000_000.0},
]


def test_the_per_annum_claim_is_caught():
    flags = check_period_claims(
        "Revenue grew from $383.3B in 2023 to $478.8B in 2026, a growth rate "
        "of approximately 24.93% per annum.", APPLE, "fiscal_year")
    assert "per annum" in flags


def test_every_rate_wording_fires():
    for phrase in ("per annum", "per year", "annually", "annualized",
                   "a CAGR of 12%", "compound annual growth",
                   "average annual growth"):
        flags = check_period_claims(
            f"Revenue rose {phrase}.", APPLE, "fiscal_year")
        assert flags, phrase


def test_the_five_year_span_is_caught():
    flags = check_period_claims(
        "NVIDIA's revenue surged, showing +254.45% growth during the "
        "five-year span.", APPLE, "fiscal_year")
    assert any("five-year" in f for f in flags)
    assert any("data covers 4" in f for f in flags)


def test_a_correct_span_passes():
    assert check_period_claims(
        "Revenue rose across the four years shown.", APPLE, "fiscal_year") == []
    assert check_period_claims(
        "Revenue rose over 4 years.", APPLE, "fiscal_year") == []


def test_a_clean_narration_is_not_flagged():
    assert check_period_claims(
        "Apple's revenue rose from $383.3B in 2023 to $478.8B in 2026, an "
        "increase of +24.92%. The low point was 2023.", APPLE,
        "fiscal_year") == []


def test_no_x_column_means_no_span_check():
    # Nothing to count periods against. The rate phrases still fire, because
    # those are wrong regardless of how many periods there are.
    assert check_period_claims("Up five years running.", APPLE, None) == []
    assert check_period_claims("Up 10% annually.", APPLE, None) == ["annually"]


class _Backend:
    """Says the wrong thing once, then the right thing."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, system, user, max_new_tokens=0):
        self.prompts.append(user)
        return self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]


def test_a_period_claim_buys_one_correction_pass():
    backend = _Backend([
        "Revenue grew from $383.3B in 2023 to $478.8B in 2026, roughly "
        "24.93% per annum.",
        "Revenue grew from $383.3B in 2023 to $478.8B in 2026, an increase "
        "of 24.92%.",
    ])
    out = narrate_chart(backend, "How has Apple's revenue moved?", APPLE,
                        x="fiscal_year", y="value", unit="USD")
    assert len(backend.prompts) == 2
    assert "per annum" not in out.text
    assert out.grounded
    assert out.ungrounded_numbers == []
    # The correction names the fault and the period count, and does not quote
    # the bad sentence back.
    assert "per annum" in backend.prompts[1]
    assert "4 period(s)" in backend.prompts[1]


def test_a_second_refusal_is_repaired_rather_than_argued_with():
    # It said the same thing twice. The count is known here, so it is written
    # in: one correction pass, then the edit, and the reader is told only if
    # something survives both.
    backend = _Backend([
        "Revenue grew from $383.3B in 2023 to $478.8B in 2026, 24.92% over "
        "the five-year period."
    ])
    out = narrate_chart(backend, "How has Apple's revenue moved?", APPLE,
                        x="fiscal_year", y="value", unit="USD")
    assert len(backend.prompts) == 2
    assert "five-year" not in out.text
    assert "four-year period" in out.text
    assert out.grounded
    assert out.ungrounded_numbers == []


def test_a_rate_phrase_is_deleted_when_it_survives_the_pass():
    backend = _Backend(["Revenue grew 24.92% per annum."])
    out = narrate_chart(backend, "How has Apple's revenue moved?", APPLE,
                        x="fiscal_year", y="value", unit="USD")
    assert out.text == "Revenue grew 24.92%."
    assert out.grounded


def test_a_structural_rate_phrase_is_reported_not_mangled():
    # "a CAGR of 12%" does not survive having its noun cut out, so it is left
    # alone and the reader is told.
    backend = _Backend(["Revenue grew at a CAGR of 24.92%."])
    out = narrate_chart(backend, "How has Apple's revenue moved?", APPLE,
                        x="fiscal_year", y="value", unit="USD")
    assert "CAGR" in out.text
    assert out.grounded is False
    assert "cagr" in out.ungrounded_numbers


def test_the_prompt_states_the_period_count():
    backend = _Backend(["Revenue rose."])
    narrate_chart(backend, "q", APPLE, x="fiscal_year", y="value", unit="USD")
    assert "Periods: 4 (2023, 2024, 2025, 2026)" in backend.prompts[0]


def test_the_span_repair_keeps_the_register_it_found():
    from chartgen.orchestrate.narrate import repair_period_claims

    assert repair_period_claims("over the five-year period", 4) == \
        "over the four-year period"
    assert repair_period_claims("over the 5-year period", 4) == \
        "over the 4-year period"
    assert repair_period_claims("across 10 years", 4) == "across 4 years"
    assert repair_period_claims("Five-year growth", 4) == "Four-year growth"
    # Already right, so left exactly as written.
    assert repair_period_claims("over the four-year period", 4) == \
        "over the four-year period"
    # Beyond the words it knows, it falls back to digits rather than guessing.
    assert repair_period_claims("over the five-year period", 15) == \
        "over the 15-year period"
    assert repair_period_claims("over the five-year period", 0) == \
        "over the five-year period"


def test_a_clean_first_attempt_costs_nothing():
    backend = _Backend([
        "Apple's revenue rose from $383.3B in 2023 to $478.8B in 2026, an "
        "increase of 24.92%."
    ])
    out = narrate_chart(backend, "How has Apple's revenue moved?", APPLE,
                        x="fiscal_year", y="value", unit="USD")
    assert len(backend.prompts) == 1
    assert out.grounded


def test_a_backend_that_raises_on_the_retry_does_not_crash_the_answer():
    class Flaky:
        name = "flaky"

        def __init__(self):
            self.calls = 0

        def generate(self, system, user, max_new_tokens=0):
            self.calls += 1
            if self.calls == 1:
                return "Revenue grew 24.93% per annum."
            raise RuntimeError("cuda out of memory")

    out = narrate_chart(Flaky(), "q", APPLE, x="fiscal_year", y="value")
    assert "narration unavailable" in out.text
    assert out.grounded

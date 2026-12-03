"""A textual answer must not be narrated as a chart.

Observed on the first real demo run, 2026-11-09. "How does Microsoft describe
its competitive risks?" routed textual at 0.885 confidence and retrieved 8 real
passages from Risk Factors, which is the system working. It then printed:

    chart  mark=text x=None y=None
      warning: the query returned no rows; nothing to chart
    narration
      The chart above shows the requested figures.

Two defects in one. The pipeline built a chart spec from zero rows on a route
that is not supposed to have any, marking the stage not-ok for a question
answered correctly. And the narration referred the reader to a chart that was
never built, which is the kind of output that gets noticed in a presentation.

The distinction that matters: a *numeric* route returning no rows is a real
failure and must still report one. Both directions are asserted here, because a
fix that silences the warning everywhere would hide the genuine case.
"""

from __future__ import annotations

import pytest

from chartgen.llm.backend import StubBackend
from chartgen.orchestrate.narrate import narrate_passages
from chartgen.orchestrate.pipeline import Pipeline
from chartgen.router.labels import LABEL_NAMES


class FakePassage:
    def __init__(self, content: str, ticker: str = "MSFT", year: int = 2026):
        self.content = content
        self.ticker = ticker
        self.section = "item1a"
        self.fiscal_year = year

    def to_dict(self):
        return {"content": self.content, "ticker": self.ticker}


PASSAGES = [
    FakePassage(
        "We face intense competition across all markets, and our competitors "
        "range from large established companies to small specialized firms. "
        "Competitive pressure could reduce our revenue and operating margins."
    ),
    FakePassage(
        "Some competitors offer products at no charge or bundle them with other "
        "offerings, which may limit our ability to price competitively."
    ),
]


class FakeRouter:
    """Routes to a fixed label with fixed confidence."""

    def __init__(self, label: str, confidence: float = 0.9):
        self.label, self.confidence = label, confidence

    def predict_proba(self, questions):
        rest = (1.0 - self.confidence) / 2.0
        row = [self.confidence if n == self.label else rest for n in LABEL_NAMES]
        return [row for _ in questions]


class FakeResult:
    def __init__(self, **kw):
        self.ok = kw.get("ok", True)
        self.rows = kw.get("rows", [])
        self.sql = kw.get("sql")
        self.attempts = kw.get("attempts", [1])
        self.error = kw.get("error")
        self.row_count = len(self.rows)
        self.seconds = 0.001
        self.passages = kw.get("passages", [])
        self.filters = {}
        self.under_returned = False


class FakeSpecialist:
    def __init__(self, result):
        self.result = result

    def run(self, question, **kw):
        return self.result


def _pipeline(label: str, rows=None, passages=()):
    return Pipeline(
        router=FakeRouter(label),
        backend=StubBackend(),
        sql_specialist=FakeSpecialist(FakeResult(rows=list(rows or []), sql="SELECT 1")),
        retrieval_specialist=FakeSpecialist(FakeResult(passages=list(passages))),
    )


def _stage(answer, name):
    for stage in answer.trace.stages:
        if stage.name == name:
            return stage
    return None


# ---------------------------------------------------------------------------
# the regression
# ---------------------------------------------------------------------------
def test_textual_route_builds_no_chart():
    answer = _pipeline("textual", passages=PASSAGES).answer("What risks?")
    assert answer.route == "textual"
    assert answer.chart is None, "a prose answer has nothing to chart"

    stage = _stage(answer, "chart")
    assert stage is not None, "the stage must still be traced, for the latency table"
    assert stage.ok is True, "skipping a chart on a textual route is not a failure"
    assert "textual route" in stage.detail.get("skipped", "")


def test_textual_narration_never_mentions_a_chart():
    answer = _pipeline("textual", passages=PASSAGES).answer(
        "How does Microsoft describe its competitive risks?")
    text = answer.narration.text.lower()
    assert "chart" not in text
    assert "series" not in text
    assert "trend" not in text
    # And it should actually report the filing's content.
    assert "competition" in text or "competitors" in text


def test_textual_route_records_no_error():
    """The observed run produced a not-ok chart stage for a correct answer."""
    answer = _pipeline("textual", passages=PASSAGES).answer("What risks?")
    assert answer.errors == []
    assert all(s.ok for s in answer.trace.stages), [
        (s.name, s.detail) for s in answer.trace.stages if not s.ok
    ]


# ---------------------------------------------------------------------------
# and the genuine failure is still reported
# ---------------------------------------------------------------------------
def test_numeric_route_with_no_rows_still_reports_a_problem():
    """The case a blanket fix would have hidden.

    A numeric question that returns nothing is a real failure: the SQL ran and
    found no data. That must stay visible.
    """
    answer = _pipeline("numeric", rows=[]).answer("What was revenue in 2024?")
    assert answer.route == "numeric"
    assert answer.chart is not None, "a numeric route must still attempt a chart"
    stage = _stage(answer, "chart")
    assert stage.ok is False
    assert any("no rows" in w for w in answer.chart.warnings)


def test_numeric_route_with_rows_is_unaffected():
    rows = [{"fiscal_year": y, "value": v, "unit": "USD"} for y, v in
            ((2024, 391035000000.0), (2025, 416161000000.0), (2026, 478834000000.0))]
    answer = _pipeline("numeric", rows=rows).answer("Revenue by fiscal year?")
    assert answer.chart is not None
    assert answer.chart.mark == "line"
    assert answer.narration.grounded, answer.narration.ungrounded_numbers
    assert "87.8B" in answer.narration.text


def test_hybrid_route_still_charts_and_narrates_both():
    rows = [{"fiscal_year": 2025, "value": 215938000000.0, "unit": "USD"},
            {"fiscal_year": 2026, "value": 300000000000.0, "unit": "USD"}]
    answer = _pipeline("hybrid", rows=rows, passages=PASSAGES).answer(
        "Do the figures bear out the risks?")
    assert answer.chart is not None
    assert len(answer.rows) == 2
    assert len(answer.passages) == 2
    assert answer.narration.used_passages == 2


# ---------------------------------------------------------------------------
# narrate_passages on its own
# ---------------------------------------------------------------------------
def test_narrate_passages_reports_the_excerpt():
    narration = narrate_passages(StubBackend(), "What risks?", PASSAGES)
    assert "competition" in narration.text.lower()
    assert "chart" not in narration.text.lower()
    assert narration.used_passages == 2
    assert narration.grounded


def test_narrate_passages_says_so_when_nothing_was_retrieved():
    narration = narrate_passages(StubBackend(), "What risks?", [])
    assert narration.used_passages == 0
    assert "did not answer" in narration.text.lower()
    assert "chart" not in narration.text.lower()


def test_a_figure_quoted_from_a_passage_counts_as_grounded():
    """Grounding for prose means the figure appears in a retrieved excerpt.

    Without that, every correctly quoted figure in a textual answer would be
    flagged, because a textual route has no data rows to check against.
    """
    from chartgen.orchestrate.narrate import check_grounding, _figures_in_passages

    passages = [FakePassage("We recorded a charge of $1.2 billion in the period.")]
    allowed = _figures_in_passages(passages)
    ok, flagged = check_grounding("The filing reports a charge of 1.2B.", allowed, {})
    assert ok, flagged

    ok, flagged = check_grounding("The filing reports a charge of 9.9B.", allowed, {})
    assert not ok
    assert flagged == ["9.9B"]

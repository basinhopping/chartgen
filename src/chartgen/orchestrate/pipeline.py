"""The compound pipeline: question in, chart plus narration out.

    route -> dispatch (SQL | retrieval | both) -> chart spec -> narration

Every stage is timed and recorded in a ``Trace``. That trace is not debug
output: it is the demo's interface, the source of the latency table in the
evaluation, and the thing that makes the architecture visible to an audience who
would otherwise see a chat box. One object serves all three so the numbers on the
screen and the numbers in the results table cannot disagree.

Clarification is a first-class outcome, not an error. When router confidence
falls below the threshold, the pipeline stops before dispatch and returns a
question instead of an answer. That is only defensible because the router is
calibrated: the threshold is chosen from the measured accuracy-versus-ask-rate
table in ``chartgen.eval.calibration.threshold_analysis``, not picked as a round
number.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from chartgen.orchestrate.chartspec import ChartSpec, build_chart_spec
from chartgen.orchestrate.narrate import (
    Narration,
    ask_clarification,
    empty_result_narration,
    narrate_chart,
    narrate_passages,
)
from chartgen.router.labels import LABEL_NAMES, RouteLabel


@dataclass
class Stage:
    name: str
    seconds: float
    ok: bool = True
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seconds": round(self.seconds, 4),
            "ms": round(self.seconds * 1000, 1),
            "ok": self.ok,
            "detail": self.detail,
        }


@dataclass
class Trace:
    stages: list[Stage] = field(default_factory=list)
    started_at: float = field(default_factory=time.perf_counter)

    def add(self, name: str, seconds: float, ok: bool = True, **detail: Any) -> Stage:
        stage = Stage(name=name, seconds=seconds, ok=ok, detail=detail)
        self.stages.append(stage)
        return stage

    @property
    def total_seconds(self) -> float:
        return time.perf_counter() - self.started_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_seconds": round(self.total_seconds, 4),
            "total_ms": round(self.total_seconds * 1000, 1),
            "stages": [s.to_dict() for s in self.stages],
        }

    def table(self) -> str:
        width = max((len(s.name) for s in self.stages), default=6)
        lines = [f"{'stage':<{width}}  {'ms':>9}  {'%':>6}  ok"]
        total = sum(s.seconds for s in self.stages) or 1.0
        for s in self.stages:
            lines.append(
                f"{s.name:<{width}}  {s.seconds * 1000:9.1f}  "
                f"{100 * s.seconds / total:5.1f}%  {'y' if s.ok else 'N'}"
            )
        lines.append(f"{'TOTAL':<{width}}  {total * 1000:9.1f}")
        return "\n".join(lines)


@dataclass
class PipelineAnswer:
    question: str
    route: str | None
    confidence: float
    probabilities: dict[str, float]
    clarifying: bool = False
    clarification: str | None = None
    chart: ChartSpec | None = None
    narration: Narration | None = None
    rows: list[dict[str, Any]] = field(default_factory=list)
    passages: list[Any] = field(default_factory=list)
    sql: str | None = None
    trace: Trace = field(default_factory=Trace)
    errors: list[str] = field(default_factory=list)

    def to_dict(self, include_spec: bool = True) -> dict[str, Any]:
        return {
            "question": self.question,
            "route": self.route,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "clarifying": self.clarifying,
            "clarification": self.clarification,
            "sql": self.sql,
            "row_count": len(self.rows),
            "rows": self.rows[:50],
            "passages": [
                p.to_dict() if hasattr(p, "to_dict") else str(p) for p in self.passages
            ],
            "chart": self.chart.spec if (include_spec and self.chart) else None,
            "chart_mark": self.chart.mark if self.chart else None,
            "chart_warnings": self.chart.warnings if self.chart else [],
            "narration": self.narration.to_dict() if self.narration else None,
            "trace": self.trace.to_dict(),
            "errors": self.errors,
        }


@dataclass
class Pipeline:
    router: Any
    backend: Any
    sql_specialist: Any | None = None
    retrieval_specialist: Any | None = None
    clarify_threshold: float = 0.60
    #: When False, a low-confidence question is answered anyway. Used by the
    #: ablation, where the clarification path would otherwise suppress rows and
    #: make the configurations incomparable.
    allow_clarification: bool = True
    narrate: bool = True

    def answer(self, question: str, force_route: str | None = None,
               allow_clarification: bool | None = None) -> PipelineAnswer:
        """Answer one question.

        ``allow_clarification`` overrides the pipeline default for this call
        only. The caller needs it because a clarification can otherwise repeat
        forever: the router asks what you meant, you answer, the answer is
        still a low-confidence question, and it asks again. Observed live,
        three times in a row. When a turn IS the answer to a clarification
        there is nothing left to clarify, so the caller passes False and the
        router's best guess is used instead of another question.
        """
        trace = Trace()

        # ---------------------------------------------------------- route
        step = time.perf_counter()
        if force_route is not None:
            route = RouteLabel(force_route)
            probabilities = {name: 0.0 for name in LABEL_NAMES}
            probabilities[route.value] = 1.0
            confidence = 1.0
            trace.add("route", time.perf_counter() - step, route=route.value, forced=True)
        else:
            probs = self.router.predict_proba([question])[0]
            probabilities = {name: float(p) for name, p in zip(LABEL_NAMES, probs)}
            best = max(probabilities, key=probabilities.get)
            route = RouteLabel(best)
            confidence = probabilities[best]
            trace.add(
                "route", time.perf_counter() - step,
                route=route.value, confidence=round(confidence, 4),
                probabilities={k: round(v, 4) for k, v in probabilities.items()},
            )

        answer = PipelineAnswer(
            question=question, route=route.value, confidence=confidence,
            probabilities=probabilities, trace=trace,
        )

        # -------------------------------------------------- clarification
        may_clarify = (self.allow_clarification if allow_clarification is None
                       else allow_clarification)
        if (
            may_clarify
            and force_route is None
            and confidence < self.clarify_threshold
        ):
            step = time.perf_counter()
            clarification = ask_clarification(self.backend, question, probabilities)
            trace.add(
                "clarify", time.perf_counter() - step,
                reason=f"confidence {confidence:.3f} < threshold {self.clarify_threshold}",
            )
            answer.clarifying = True
            answer.clarification = clarification.text
            answer.narration = clarification
            return answer

        wants_numeric = route in (RouteLabel.NUMERIC, RouteLabel.HYBRID)
        wants_text = route in (RouteLabel.TEXTUAL, RouteLabel.HYBRID)

        # ------------------------------------------------------- SQL arm
        #: Kept for the narration step, which has to tell three situations
        #: apart that all arrive as an empty row list: the query failed, the
        #: query ran and matched nothing, and the question asks for something
        #: this corpus does not contain. Narrating them identically is what
        #: produced invented figures over zero rows.
        sql_error: str | None = None
        sql_unanswerable = False
        if wants_numeric:
            step = time.perf_counter()
            if self.sql_specialist is None:
                trace.add("sql", time.perf_counter() - step, ok=False,
                          error="no SQL specialist configured")
                answer.errors.append("no SQL specialist configured")
                sql_error = "no SQL specialist configured"
            else:
                result = self.sql_specialist.run(question)
                trace.add(
                    "sql", result.seconds, ok=result.ok,
                    attempts=len(result.attempts), rows=result.row_count,
                    error=result.error, sql=result.sql,
                    unanswerable=getattr(result, "unanswerable", False),
                )
                answer.sql = result.sql
                answer.rows = result.rows
                sql_unanswerable = bool(getattr(result, "unanswerable", False))
                if not result.ok and result.error:
                    sql_error = result.error
                    answer.errors.append(f"sql: {result.error}")

        # ------------------------------------------------- retrieval arm
        if wants_text:
            step = time.perf_counter()
            if self.retrieval_specialist is None:
                trace.add("retrieval", time.perf_counter() - step, ok=False,
                          error="no retrieval specialist configured")
                answer.errors.append("no retrieval specialist configured")
            else:
                result = self.retrieval_specialist.run(question)
                trace.add(
                    "retrieval", result.seconds, ok=result.ok,
                    passages=len(result.passages), filters=result.filters,
                    under_returned=result.under_returned, error=result.error,
                )
                answer.passages = list(result.passages)
                if not result.ok and result.error:
                    answer.errors.append(f"retrieval: {result.error}")

        # ------------------------------------------------------- chart
        # Only a route that asked for figures gets a chart. A textual route has
        # no rows by design, and building a chart from none produced a spec
        # carrying "the query returned no rows; nothing to chart" plus a stage
        # marked not-ok, for a question that was answered correctly. A numeric
        # route that returns no rows is a real failure and still reports one.
        step = time.perf_counter()
        unit = None
        if answer.rows:
            units = {r.get("unit") for r in answer.rows if r.get("unit")}
            unit = next(iter(units)) if len(units) == 1 else None

        chart = None
        if wants_numeric:
            chart = build_chart_spec(answer.rows, question=question, backend=self.backend)
            # A warning is a note, not a failure. The common case is the
            # backend suggesting 'line' for a single ordinal x, which
            # build_chart_spec correctly downgrades to 'bar' and records. Under
            # ``ok=not chart.warnings`` that put a failed stage on essentially
            # every numeric answer, which in a demo trace reads as a broken
            # system rather than a working adaptation. The genuine no-chart
            # cases are exactly the ones build_chart_spec returns with mark
            # 'text': no rows, or no numeric column to plot.
            trace.add(
                "chart", time.perf_counter() - step,
                ok=chart.mark != "text", mark=chart.mark, x=chart.x, y=chart.y,
                warnings=chart.warnings,
            )
        else:
            trace.add(
                "chart", time.perf_counter() - step, ok=True,
                skipped="textual route: the answer is prose, so there is nothing to chart",
            )
        answer.chart = chart

        # ---------------------------------------------------- narration
        if self.narrate:
            step = time.perf_counter()
            # A numeric route that produced no rows never reaches the
            # generator. See narrate.empty_result_narration for why this is a
            # branch here rather than a line in the prompt: the model writes a
            # confident answer over an empty result every time, and the
            # grounding check can only report that afterwards.
            if wants_numeric and not answer.rows:
                narration = empty_result_narration(
                    sql_error=sql_error,
                    unanswerable=sql_unanswerable,
                    has_passages=bool(answer.passages),
                )
                if answer.passages:
                    # Hybrid with half an answer: the figures are gone but the
                    # prose is real, so describe the prose rather than nothing.
                    from_passages = narrate_passages(
                        self.backend, question, answer.passages)
                    narration = Narration(
                        text=narration.text + "\n\n" + from_passages.text,
                        seconds=from_passages.seconds,
                        grounded=from_passages.grounded,
                        ungrounded_numbers=from_passages.ungrounded_numbers,
                        used_passages=from_passages.used_passages,
                    )
            elif chart is None:
                # Prose answer, prose narration. Narrating this through
                # narrate_chart made the model describe a chart that was never
                # built: "The chart above shows the requested figures."
                narration = narrate_passages(self.backend, question, answer.passages)
            else:
                narration = narrate_chart(
                    self.backend, question, answer.rows,
                    x=chart.x, y=chart.y, unit=unit, passages=answer.passages,
                    # The colour column IS the series column: a chart drawing
                    # one line per ticker must be narrated one company at a
                    # time, or the summary computes a change between them.
                    series=chart.color,
                    # A categorical x means there is no trend to describe; see
                    # narrate.summarize_series.
                    ordered=chart.x_is_ordered,
                )
            trace.add(
                "narrate", narration.seconds,
                ok=narration.grounded,
                grounded=narration.grounded,
                ungrounded_numbers=narration.ungrounded_numbers,
                used_passages=narration.used_passages,
            )
            answer.narration = narration
            if not narration.grounded:
                answer.errors.append(
                    f"narration contains figures not present in the data: "
                    f"{narration.ungrounded_numbers}"
                )

        return answer


def latency_summary(answers: Sequence[PipelineAnswer]) -> dict[str, Any]:
    """Per-stage p50/p95 across a batch. Feeds the latency table."""
    import numpy as np

    by_stage: dict[str, list[float]] = {}
    totals: list[float] = []
    for answer in answers:
        seen: set[str] = set()
        for stage in answer.trace.stages:
            by_stage.setdefault(stage.name, []).append(stage.seconds)
            seen.add(stage.name)
        totals.append(sum(s.seconds for s in answer.trace.stages))

    def stats(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=float)
        return {
            "n": int(arr.size),
            "mean_ms": round(float(arr.mean()) * 1000, 1),
            "p50_ms": round(float(np.percentile(arr, 50)) * 1000, 1),
            "p95_ms": round(float(np.percentile(arr, 95)) * 1000, 1),
            "max_ms": round(float(arr.max()) * 1000, 1),
        }

    return {
        "n_questions": len(answers),
        "total": stats(totals) if totals else {},
        "stages": {name: stats(vals) for name, vals in sorted(by_stage.items())},
    }

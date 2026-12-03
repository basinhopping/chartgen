"""The five-configuration ablation.

Model and data are held fixed; only the architecture changes. That is the whole
design: any difference between rows is attributable to the architecture rather
than to a bigger model or more data.

    monolithic   one decoder answering directly, no specialists
    always_sql   every question to the SQL specialist
    always_rag   every question to the retrieval specialist
    router       the full system
    oracle       the full system routed on gold labels

The oracle row does the most work and is the reason this table is worth building.
Without it, a disappointing end-to-end score has no diagnosis: routing error and
specialist error are indistinguishable. With it:

    oracle ~ router   -> routing is fine, the specialists are the ceiling
    oracle >> router  -> routing is the bottleneck, and the gap is its cost

The always_* rows bound the other direction: if always_sql matches the router,
the routing decision is not earning its keep on this question set, which is a
result worth reporting rather than hiding.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from chartgen.config import Settings

CONFIGURATIONS = ("monolithic", "always_sql", "always_rag", "router", "oracle")


@dataclass
class ItemResult:
    question: str
    gold_route: str | None
    configuration: str
    predicted_route: str | None
    correct: bool
    rows: int
    passages: int
    clarified: bool
    seconds: float
    error: str | None = None


@dataclass
class AblationReport:
    rows: list[dict[str, Any]] = field(default_factory=list)
    items: list[ItemResult] = field(default_factory=list)
    n_questions: int = 0
    wall_seconds: float = 0.0

    def table(self) -> str:
        if not self.rows:
            return "(no results)"
        header = (
            f"{'configuration':14s} {'answered':>9s} {'route acc':>10s} "
            f"{'has data':>9s} {'clarified':>10s} {'p50 ms':>8s} {'p95 ms':>8s}"
        )
        lines = [header, "-" * len(header)]
        for row in self.rows:
            lines.append(
                f"{row['configuration']:14s} {row['answered']:>9d} "
                f"{_fmt(row.get('route_accuracy')):>10s} "
                f"{row['has_data']:>9d} {row['clarified']:>10d} "
                f"{row['p50_ms']:>8.0f} {row['p95_ms']:>8.0f}"
            )
        lines.append("")
        lines.append(self.diagnosis())
        return "\n".join(lines)

    def diagnosis(self) -> str:
        by_name = {r["configuration"]: r for r in self.rows}
        router = by_name.get("router")
        oracle = by_name.get("oracle")
        if not router or not oracle:
            return "(oracle or router row missing; no diagnosis)"
        gap = (oracle.get("has_data_rate") or 0) - (router.get("has_data_rate") or 0)
        parts = [f"Oracle minus router on answered-with-data rate: {gap:+.3f}."]
        if abs(gap) < 0.02:
            parts.append(
                "Routing is not the bottleneck: perfect routing would barely change "
                "the outcome. Improve the specialists, not the router."
            )
        else:
            parts.append(
                "Routing is costing real end-to-end performance; the gap is the "
                "headroom a better router would recover."
            )
        always_sql = by_name.get("always_sql")
        if always_sql and router:
            delta = (router.get("has_data_rate") or 0) - (always_sql.get("has_data_rate") or 0)
            parts.append(
                f"Router minus always-SQL: {delta:+.3f}."
                + (
                    " Routing is not beating the trivial always-SQL policy on this "
                    "question set, which must be reported."
                    if delta <= 0.01
                    else " Routing beats the trivial always-SQL policy."
                )
            )
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_questions": self.n_questions,
            "wall_seconds": round(self.wall_seconds, 2),
            "configurations": self.rows,
            "diagnosis": self.diagnosis(),
            "items": [vars(i) for i in self.items],
        }


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def evaluate_configurations(
    pipeline: Any,
    questions: Sequence[tuple[str, str | None]],
    configurations: Sequence[str] = CONFIGURATIONS,
) -> AblationReport:
    """Run every configuration over the same questions.

    ``questions`` is ``[(question, gold_route_or_None), ...]``.

    Clarification is disabled for every configuration. It is a genuine feature of
    the router system, but leaving it on makes the rows incomparable: the router
    row would decline some questions while the always_* rows answer all of them,
    so a lower score could mean better behaviour. Its effect is measured
    separately via ``threshold_analysis``.
    """
    import numpy as np

    report = AblationReport(n_questions=len(questions))
    started = time.perf_counter()
    previous = pipeline.allow_clarification
    pipeline.allow_clarification = False

    try:
        for configuration in configurations:
            latencies: list[float] = []
            answered = has_data = clarified = 0
            route_hits = route_total = 0

            for question, gold in questions:
                forced = _forced_route(configuration, gold)
                sql_on = pipeline.sql_specialist
                rag_on = pipeline.retrieval_specialist
                if configuration == "monolithic":
                    # No specialists at all: the decoder answers from the
                    # question alone. Measures what the compound architecture
                    # is being compared against.
                    pipeline.sql_specialist = None
                    pipeline.retrieval_specialist = None
                try:
                    answer = pipeline.answer(question, force_route=forced)
                except Exception as exc:
                    report.items.append(ItemResult(
                        question, gold, configuration, None, False, 0, 0, False,
                        0.0, f"{type(exc).__name__}: {exc}",
                    ))
                    continue
                finally:
                    pipeline.sql_specialist = sql_on
                    pipeline.retrieval_specialist = rag_on

                elapsed = sum(s.seconds for s in answer.trace.stages)
                latencies.append(elapsed)
                answered += 1
                got_data = bool(answer.rows) or bool(answer.passages)
                has_data += int(got_data)
                clarified += int(answer.clarifying)

                correct = False
                if gold is not None and configuration == "router":
                    route_total += 1
                    correct = answer.route == gold
                    route_hits += int(correct)

                report.items.append(ItemResult(
                    question=question, gold_route=gold, configuration=configuration,
                    predicted_route=answer.route, correct=correct,
                    rows=len(answer.rows), passages=len(answer.passages),
                    clarified=answer.clarifying, seconds=elapsed,
                    error="; ".join(answer.errors) or None,
                ))

            arr = np.asarray(latencies or [0.0], dtype=float)
            report.rows.append({
                "configuration": configuration,
                "answered": answered,
                "has_data": has_data,
                "has_data_rate": round(has_data / answered, 4) if answered else 0.0,
                "clarified": clarified,
                "route_accuracy": (
                    round(route_hits / route_total, 4) if route_total else None
                ),
                "p50_ms": float(np.percentile(arr, 50)) * 1000,
                "p95_ms": float(np.percentile(arr, 95)) * 1000,
                "mean_ms": float(arr.mean()) * 1000,
            })
    finally:
        pipeline.allow_clarification = previous

    report.wall_seconds = time.perf_counter() - started
    return report


def _forced_route(configuration: str, gold: str | None) -> str | None:
    if configuration == "always_sql":
        return "numeric"
    if configuration == "always_rag":
        return "textual"
    if configuration == "oracle":
        return gold
    if configuration == "monolithic":
        # Route is irrelevant with no specialists; hybrid keeps the trace shape
        # comparable to the router row.
        return "hybrid"
    return None  # router: use the real router


def load_eval_questions(settings: Settings, limit: int | None = None):
    """Load the hand-written test set, or fall back to generated examples.

    The hand-written set is the one that counts. Until it exists, the generated
    examples keep the harness runnable, and the report says which was used so a
    number from the fallback cannot be mistaken for the real thing.
    """
    path = settings.data_dir / "processed" / "router_test.jsonl"
    if path.is_file():
        from chartgen.router.datagen import read_jsonl

        rows = read_jsonl(path)
        out = [(r.question, r.label) for r in rows]
        return (out[:limit] if limit else out), "hand_written"

    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split

    examples = generate(n_per_class=200, seed=0)
    split = make_split(examples, "template_disjoint", 0.25, 0)
    out = [(e.question, e.label) for e in split.dev]
    return (out[:limit] if limit else out), "generated_fallback"


def run_ablation(
    settings: Settings | None = None,
    offline: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """CLI entry point: build the pipeline, run the ablation, write the record."""
    from chartgen.cli import _build_pipeline
    from chartgen.experiment.registry import Registry, RunRecord, timed

    settings = settings or Settings.load()
    settings.ensure_dirs()
    pipeline = _build_pipeline(settings, offline=offline)
    questions, source = load_eval_questions(settings, limit)
    print(f"{len(questions)} questions from {source}")
    if source == "generated_fallback":
        print(
            "NOTE: using generated examples. These numbers measure the harness, "
            "not the system. Write data/processed/router_test.jsonl before "
            "reporting anything."
        )

    report = evaluate_configurations(pipeline, questions)
    registry = Registry(settings.artifact_dir / "runs")
    record = RunRecord(
        experiment="ablation",
        config={"offline": offline, "question_source": source,
                "n_questions": len(questions)},
        notes=f"source={source}",
    )
    with timed(record, registry):
        record.metrics = {
            row["configuration"]: row["has_data_rate"] for row in report.rows
        }
        record.extra = report.to_dict()

    run_dir = registry.root / record.run_id
    (run_dir / "ablation.json").write_text(
        json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    return {
        "table": report.table(),
        "run_dir": str(run_dir),
        "source": source,
        "report": report.to_dict(),
    }

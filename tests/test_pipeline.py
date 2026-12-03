"""Pipeline, dataset and server tests.

Everything here runs with no GPU, no model weights and no database: the stub
backend, hashed features and a fake connection stand in. That is deliberate --
these tests have to run on a laptop before any node time is booked.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeCursor:
    """Answers the two query shapes the specialists issue."""

    def __init__(self, rows, names):
        self._rows, self._names = rows, names
        self.executed: list[str] = []

    @property
    def description(self):
        return [(n, None, None, None, None, None, None) for n in self._names]

    def execute(self, sql, params=None):
        self.executed.append(sql)

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConnection:
    def __init__(self, rows, names):
        self.cursor_obj = FakeCursor(rows, names)
        self.closed = False

    def cursor(self):
        return self.cursor_obj

    def close(self):
        self.closed = True


def fake_numeric_connect():
    rows = [(2020, 245.0e9, "USD"), (2021, 274.0e9, "USD"), (2022, 303.0e9, "USD"),
            (2023, 333.0e9, "USD"), (2024, 362.0e9, "USD")]
    return FakeConnection(rows, ["fiscal_year", "value", "unit"])


@pytest.fixture
def stub_pipeline():
    from chartgen.db.schema_card import static_card
    from chartgen.llm.backend import StubBackend
    from chartgen.orchestrate.pipeline import Pipeline
    from chartgen.router.arms import TfidfArm, TfidfConfig
    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split
    from chartgen.specialists.sql_specialist import SqlSpecialist

    backend = StubBackend()
    examples = generate(n_per_class=120, seed=0)
    split = make_split(examples, "template_disjoint", 0.25, 0)
    router = TfidfArm(TfidfConfig())
    router.fit(split.train)
    sql = SqlSpecialist(backend=backend, card=static_card(),
                        connect=fake_numeric_connect, row_limit=500)
    return Pipeline(router=router, backend=backend, sql_specialist=sql,
                    retrieval_specialist=None, clarify_threshold=0.60)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def test_dataset_is_balanced_deterministic_and_unique():
    from chartgen.router.datagen import generate, summarize

    examples = generate(n_per_class=200, seed=0)
    summary = summarize(examples)
    assert summary["total"] == 600
    assert set(summary["by_label"].values()) == {200}
    assert summary["unique_questions"] == 600
    assert summary["templates_used"] == summary["templates_available"]
    assert [e.question for e in generate(60, seed=7)] == \
           [e.question for e in generate(60, seed=7)]
    assert [e.question for e in generate(60, seed=7)] != \
           [e.question for e in generate(60, seed=8)]


def test_every_class_has_contrastive_templates():
    """The contrastive subset is the only honest measurement surface; a class
    without one cannot be evaluated for keyword leakage."""
    from chartgen.router.datagen import TEMPLATES_BY_LABEL

    for label, templates in TEMPLATES_BY_LABEL.items():
        contrastive = [t for t in templates if t.difficulty == "contrastive"]
        assert contrastive, f"{label.value} has no contrastive templates"


def test_random_split_is_at_ceiling_and_template_disjoint_is_not():
    """The finding this project's methodology rests on. If this test starts
    failing, the templates changed materially and
    artifacts/findings/001_dataset_leakage.md needs rereading.
    """
    from chartgen.router.arms import TfidfArm, TfidfConfig, labels_to_indices
    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split

    examples = generate(n_per_class=200, seed=0)
    scores = {}
    for strategy in ("random", "template_disjoint"):
        split = make_split(examples, strategy, 0.25, 0)
        arm = TfidfArm(TfidfConfig())
        arm.fit(split.train)
        pred = arm.predict_proba([e.question for e in split.dev]).argmax(axis=1)
        scores[strategy] = float(np.mean(pred == labels_to_indices(split.dev)))

    assert scores["random"] > 0.95, (
        f"random split no longer at ceiling ({scores['random']:.3f}); the "
        f"leakage finding may no longer hold"
    )
    assert scores["template_disjoint"] < scores["random"] - 0.10, (
        f"template_disjoint ({scores['template_disjoint']:.3f}) is too close to "
        f"random ({scores['random']:.3f}); the split may not be holding out "
        f"templates properly"
    )


def test_template_disjoint_split_shares_no_templates():
    from chartgen.router.datagen import generate
    from chartgen.router.splits import template_disjoint_split

    for seed in range(5):
        split = template_disjoint_split(generate(90, seed=0), 0.25, seed)
        train_templates = {e.template_id for e in split.train}
        dev_templates = {e.template_id for e in split.dev}
        assert not (train_templates & dev_templates)
        # Every label must survive in dev, or the dev metric is undefined.
        assert len({e.label for e in split.dev}) == 3


def test_subsample_is_stratified():
    from chartgen.router.datagen import generate
    from chartgen.router.splits import subsample

    rows = subsample(generate(200, seed=0), 50, seed=0)
    counts = {}
    for row in rows:
        counts[row.label] = counts.get(row.label, 0) + 1
    assert len(rows) == 50
    assert max(counts.values()) - min(counts.values()) <= 1


# ---------------------------------------------------------------------------
# Router end to end
# ---------------------------------------------------------------------------


def test_router_experiment_runs_end_to_end():
    from chartgen.router.cache import build_bank
    from chartgen.router.datagen import generate
    from chartgen.router.features import HashedFeatureConfig, HashedFeatures
    from chartgen.router.head import HeadConfig
    from chartgen.router.train import ExperimentSpec, run_router_experiment

    examples = generate(n_per_class=120, seed=0)
    bank = build_bank(
        HashedFeatures(HashedFeatureConfig(dim=256, n_layers=6)),
        [e.question for e in examples],
    )
    out = run_router_experiment(examples, bank, ExperimentSpec(
        arm="hashed", layer=-1, split="template_disjoint", seed=0,
        head=HeadConfig(max_epochs=80, patience=15),
    ))
    assert 0.0 <= out["accuracy"] <= 1.0
    assert out["_gate"]["passed"] is True
    assert out["n_train"] > 0
    assert len(out["_confusion"]) == 3
    assert out["_thresholds"], "threshold table must be populated"


def test_layer_sweep_reuses_one_feature_bank():
    """The economic claim of the project: all layers from one forward pass."""
    from chartgen.router.cache import build_bank
    from chartgen.router.datagen import generate
    from chartgen.router.features import HashedFeatureConfig, HashedFeatures
    from chartgen.router.head import HeadConfig
    from chartgen.router.train import ExperimentSpec, run_router_experiment

    examples = generate(n_per_class=90, seed=0)
    extractor = HashedFeatures(HashedFeatureConfig(dim=128, n_layers=8))
    calls = {"n": 0}
    original = extractor.encode_all_layers

    def counted(texts):
        calls["n"] += 1
        return original(texts)

    extractor.encode_all_layers = counted
    bank = build_bank(extractor, [e.question for e in examples])
    assert calls["n"] == 1

    for layer in (0, 4, 8, "mean"):
        run_router_experiment(examples, bank, ExperimentSpec(
            arm="hashed", layer=layer, seed=0, run_gate=False,
            head=HeadConfig(max_epochs=40, patience=10),
        ))
    assert calls["n"] == 1, "the sweep recomputed features instead of slicing the bank"


def test_head_backends_agree():
    """The numpy reference and the torch production path must match."""
    torch = pytest.importorskip("torch")  # noqa: F841
    from chartgen.router.head import HeadConfig, LinearHead

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 24))
    y = np.argmax(X @ rng.normal(size=(24, 3)), axis=1)

    results = {}
    for backend in ("numpy", "torch"):
        head = LinearHead(HeadConfig(max_epochs=120, seed=0, backend=backend))
        head.fit(X[:160], y[:160], X[160:], y[160:])
        results[backend] = float(np.mean(head.predict(X[160:]) == y[160:]))
    assert abs(results["numpy"] - results["torch"]) < 0.12, results


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def test_pipeline_answers_a_numeric_question(stub_pipeline):
    answer = stub_pipeline.answer("What was Microsoft's total assets in 2023?")
    assert answer.route in {"numeric", "textual", "hybrid"}
    if not answer.clarifying:
        assert answer.sql
        assert answer.rows
        assert answer.chart is not None
        assert answer.narration is not None
        names = [s.name for s in answer.trace.stages]
        assert "route" in names and "chart" in names


def test_forced_route_bypasses_the_router(stub_pipeline):
    answer = stub_pipeline.answer("anything at all", force_route="numeric")
    assert answer.route == "numeric"
    assert answer.confidence == 1.0
    assert answer.clarifying is False


def test_low_confidence_triggers_clarification_and_stops(stub_pipeline):
    stub_pipeline.clarify_threshold = 1.01  # force it
    answer = stub_pipeline.answer("How did it do last year?")
    assert answer.clarifying is True
    assert answer.clarification
    assert answer.rows == []
    assert [s.name for s in answer.trace.stages] == ["route", "clarify"]


def test_clarification_can_be_disabled_for_the_ablation(stub_pipeline):
    stub_pipeline.clarify_threshold = 1.01
    stub_pipeline.allow_clarification = False
    answer = stub_pipeline.answer("How did it do last year?")
    assert answer.clarifying is False


def test_trace_records_every_stage_with_timing(stub_pipeline):
    answer = stub_pipeline.answer("Plot Microsoft total assets from 2020 to 2024",
                                  force_route="numeric")
    assert answer.trace.total_seconds > 0
    for stage in answer.trace.stages:
        assert stage.seconds >= 0
    payload = answer.to_dict()
    assert payload["trace"]["stages"]
    json.dumps(payload, default=str)  # must be serialisable for the server


def test_missing_specialist_is_an_error_not_a_crash():
    from chartgen.llm.backend import StubBackend
    from chartgen.orchestrate.pipeline import Pipeline

    class AlwaysNumeric:
        name = "fake"

        def predict_proba(self, questions):
            return np.tile([1.0, 0.0, 0.0], (len(questions), 1))

    pipeline = Pipeline(router=AlwaysNumeric(), backend=StubBackend(),
                        sql_specialist=None, retrieval_specialist=None)
    answer = pipeline.answer("What was revenue in 2023?")
    assert answer.errors
    assert answer.chart is not None  # still produces a (empty) chart


def test_sql_specialist_retries_once_on_a_rejected_query():
    from chartgen.db.schema_card import static_card
    from chartgen.specialists.sql_specialist import SqlSpecialist

    class BadThenGood:
        name = "fake"

        def __init__(self):
            self.calls = 0

        def generate(self, system, user, max_new_tokens=400):
            self.calls += 1
            if self.calls == 1:
                return "DROP TABLE companies"
            # Filters on metric: a query that neither filters on it nor
            # returns it is rejected by the specialist's schema-semantics
            # check, since its rows mix metrics with no way to tell them
            # apart. See tests/test_sql_semantics.py.
            return ("SELECT fiscal_year, value, unit FROM v_annual_metrics "
                    "WHERE metric = 'revenue' LIMIT 5")

    backend = BadThenGood()
    spec = SqlSpecialist(backend=backend, card=static_card(),
                         connect=fake_numeric_connect, max_attempts=2)
    result = spec.run("anything")
    assert backend.calls == 2
    assert result.ok is True
    assert len(result.attempts) == 2
    assert result.attempts[0].stage == "validate"
    assert result.attempts[1].stage == "ok"


def test_retrieval_filter_inference_is_conservative():
    from chartgen.specialists.retrieval_specialist import infer_filters

    filters = infer_filters("What risks does AAPL cite about cybersecurity in 2023?",
                            known_tickers={"AAPL", "MSFT"})
    assert filters["tickers"] == ["AAPL"]
    assert filters["section"] == "item1a"
    assert filters["fiscal_year"] == 2023

    # An English word that looks like a ticker must not become a filter.
    assert "tickers" not in infer_filters("What are ALL the risks?",
                                          known_tickers={"ALL"})


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------


def test_ablation_covers_every_configuration(stub_pipeline):
    from chartgen.eval.ablation import CONFIGURATIONS, evaluate_configurations

    questions = [
        ("What was Microsoft's total assets in 2023?", "numeric"),
        ("What risks does Apple cite about cybersecurity?", "textual"),
        ("Show revenue and explain the change", "hybrid"),
    ]
    report = evaluate_configurations(stub_pipeline, questions)
    assert {r["configuration"] for r in report.rows} == set(CONFIGURATIONS)
    router_row = next(r for r in report.rows if r["configuration"] == "router")
    assert router_row["route_accuracy"] is not None
    assert "Oracle minus router" in report.diagnosis()
    # Clarification must be restored afterwards.
    assert stub_pipeline.allow_clarification is True


# ---------------------------------------------------------------------------
# Demo server
# ---------------------------------------------------------------------------


def test_demo_server_serves_page_health_and_ask(stub_pipeline):
    from chartgen.demo.server import serve_in_thread

    httpd, _thread, port = serve_in_thread(stub_pipeline, port=0)
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/", timeout=10) as response:
            assert response.status == 200
            assert b"vega-lite" in response.read()

        with urllib.request.urlopen(base + "/health", timeout=10) as response:
            health = json.loads(response.read())
            assert health["ok"] is True

        request = urllib.request.Request(
            base + "/ask",
            data=json.dumps({"question": "What was Microsoft's total assets in 2023?"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read())
        assert payload["route"]
        assert payload["trace"]["stages"]

        # Error paths
        for body, status in (({}, 400), ({"question": "  "}, 400),
                             ({"question": "x" * 3000}, 400)):
            request = urllib.request.Request(
                base + "/ask", data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with pytest.raises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=10)
            assert caught.value.code == status

        # Static path traversal must not escape the static directory.
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(base + "/static/../../../etc/passwd", timeout=10)
        assert caught.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# Experiment infrastructure
# ---------------------------------------------------------------------------


def test_registry_records_a_failed_run(tmp_path):
    from chartgen.experiment.registry import Registry, RunRecord, timed

    registry = Registry(tmp_path / "runs")
    record = RunRecord(experiment="t", config={"arm": "x"})
    with pytest.raises(RuntimeError):
        with timed(record, registry):
            raise RuntimeError("OOM")
    rows = registry.list_runs("t")
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert "OOM" in registry.load(rows[0]["run_id"])["notes"]


def test_sweep_resumes_and_shards(tmp_path):
    from chartgen.experiment.registry import Registry
    from chartgen.experiment.sweep import grid, run_sweep

    registry = Registry(tmp_path / "runs")
    configs = grid(a=[1, 2, 3], b=["x", "y"])

    def run_fn(seed, **config):
        return {"accuracy": 0.5 + 0.1 * config["a"]}

    first = run_sweep("s", configs, run_fn, registry=registry, seeds=[0], progress=None)
    assert len(first.results) == 6
    second = run_sweep("s", configs, run_fn, registry=registry, seeds=[0], progress=None)
    assert len(second.results) == 0
    assert len(second.skipped) == 6

    counts = [
        len(run_sweep("sh", configs, run_fn, registry=None, seeds=[0],
                      shard=s, n_shards=3, progress=None).results)
        for s in range(3)
    ]
    assert sum(counts) == 6


def test_sweep_stops_at_the_deadline_and_keeps_finished_results(tmp_path):
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from chartgen.experiment.deadline import Deadline
    from chartgen.experiment.sweep import grid, run_sweep

    tz = ZoneInfo("America/Los_Angeles")
    past = Deadline(stop_at=datetime.now(tz) - timedelta(seconds=1),
                    tz="America/Los_Angeles", reason="test")
    result = run_sweep("d", grid(a=list(range(8))), lambda seed, **c: {"accuracy": 1.0},
                       registry=None, seeds=[0], deadline=past, progress=None)
    assert result.stopped_early is True
    assert "cutoff" in result.stop_reason.lower()


def test_results_doc_has_the_required_sections(tmp_path):
    from chartgen.experiment.registry import Registry
    from chartgen.experiment.resultsdoc import write_results_doc
    from chartgen.experiment.seeds import run_seeds

    agg = run_seeds(lambda s: {"accuracy": 0.8 + s * 0.01}, seeds=range(5))
    path = write_results_doc(
        tmp_path / "r.md", title="T", experiment="e", agg=agg,
        registry=Registry(tmp_path / "runs"),
        findings=["f1"], what_was_done="w", how_i_found_this="h",
    )
    text = path.read_text()
    for heading in ("## Findings summary", "## What was done", "## How I found this",
                    "## Full detail", "## Comparison with previous best"):
        assert heading in text
    assert "Total run time" in text
    # Findings must come before methodology.
    assert text.index("## Findings summary") < text.index("## What was done")

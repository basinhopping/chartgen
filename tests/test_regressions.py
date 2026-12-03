"""Regression tests for bugs found during the initial build.

Each test here corresponds to a specific defect that was caught, with the
failure it prevents stated in the docstring. They are grouped in one file on
purpose: this is the list of things that have actually gone wrong in this
codebase, and it is worth being able to read it top to bottom.

Every one of these failures was silent. None raised an exception, none produced
a NaN, and all of them would have shown up as a plausible-looking number.
"""

from __future__ import annotations

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. Last-token pooling under right padding
# ---------------------------------------------------------------------------


def test_last_token_pooling_uses_mask_not_final_index():
    """Taking hidden[:, -1] under right padding reads a PAD position.

    It does not error and does not produce NaN; it produces a representation of
    the padding token, and the router quietly loses most of its accuracy.
    """
    from chartgen.router.features import pool_hidden

    batch, seq, dim = 3, 5, 4
    hidden = np.zeros((batch, seq, dim), dtype=np.float32)
    for b in range(batch):
        for s in range(seq):
            hidden[b, s, :] = (b + 1) * 100 + s
    # Right padding: 5, 3 and 1 real tokens.
    mask = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])

    pooled = pool_hidden(hidden, mask, "last")
    assert list((pooled[:, 0] % 100).astype(int)) == [4, 2, 0]

    naive = hidden[:, -1, :]
    assert not np.allclose(naive, pooled), "the naive index must differ, or the test is vacuous"


def test_masked_mean_uses_per_row_denominator():
    from chartgen.router.features import pool_hidden

    hidden = np.zeros((2, 4, 1), dtype=np.float32)
    hidden[0, :, 0] = [1, 2, 3, 4]
    hidden[1, :, 0] = [10, 20, 0, 0]
    mask = np.array([[1, 1, 1, 1], [1, 1, 0, 0]])
    pooled = pool_hidden(hidden, mask, "mean")
    assert pooled[0, 0] == pytest.approx(2.5)
    assert pooled[1, 0] == pytest.approx(15.0)  # not 7.5


def test_layer_mean_excludes_the_embedding_output():
    """hidden_states[0] is the embedding output, not a transformer layer.

    Averaging it into "mean over layers" mixes an un-contextualised
    representation into the mean.
    """
    from chartgen.router.features import select_layers

    layers = np.stack([np.full((2, 3), float(i)) for i in range(5)])
    assert select_layers(layers, "mean")[0, 0] == pytest.approx(2.5)  # mean(1..4)
    assert select_layers(layers, 0)[0, 0] == 0.0
    assert select_layers(layers, -1)[0, 0] == 4.0


# ---------------------------------------------------------------------------
# 2. Fiscal year must come from the period, not the filing's fy field
# ---------------------------------------------------------------------------


def test_fiscal_year_derived_from_period_not_fy_field():
    """A 10-K restates prior years, and every restated row carries the FILING's
    fy. Trusting it collapses three years of history onto one year, with every
    individual figure correct.
    """
    from chartgen.ingest.xbrl import iter_facts

    payload = {
        "cik": 320193,
        "facts": {"us-gaap": {"Revenues": {"label": "Revenues", "units": {"USD": [
            {"start": "2023-10-01", "end": "2024-09-28", "val": 391, "accn": "a-24",
             "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
            {"start": "2022-10-01", "end": "2023-09-30", "val": 383, "accn": "a-24",
             "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
            {"start": "2021-10-01", "end": "2022-09-24", "val": 394, "accn": "a-24",
             "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
        ]}}}},
    }
    facts = list(iter_facts(payload))
    assert sorted(f.fiscal_year for f in facts) == [2022, 2023, 2024]


def test_instantaneous_facts_have_no_period_start():
    from chartgen.ingest.xbrl import iter_facts

    payload = {
        "cik": 1,
        "facts": {"us-gaap": {
            "Assets": {"units": {"USD": [
                {"end": "2024-09-28", "val": 5, "accn": "a", "fy": 2024,
                 "fp": "FY", "form": "10-K", "filed": "2024-11-01"}]}},
            "Revenues": {"units": {"USD": [
                {"start": "2023-10-01", "end": "2024-09-28", "val": 9, "accn": "a",
                 "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"}]}},
        }},
    }
    by_concept = {f.concept: f for f in iter_facts(payload)}
    assert by_concept["Assets"].is_instant is True
    assert by_concept["Assets"].period_start is None
    assert by_concept["Revenues"].is_instant is False
    assert by_concept["Revenues"].period_start is not None


def test_deduplicate_keeps_latest_filing():
    from chartgen.ingest.xbrl import iter_facts, deduplicate

    payload = {
        "cik": 1,
        "facts": {"us-gaap": {"Revenues": {"units": {"USD": [
            {"start": "2022-10-01", "end": "2023-09-30", "val": 100, "accn": "a-23",
             "fy": 2023, "fp": "FY", "form": "10-K", "filed": "2023-11-03"},
            {"start": "2022-10-01", "end": "2023-09-30", "val": 999, "accn": "a-24",
             "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01"},
        ]}}}},
    }
    deduped = deduplicate(iter_facts(payload))
    assert len(deduped) == 1
    assert deduped[0].value == 999


# ---------------------------------------------------------------------------
# 3. Section extraction: the table-of-contents trap
# ---------------------------------------------------------------------------


def _fake_10k(risk: str, mda: str) -> str:
    return f"""<html><body>
    <p>TABLE OF CONTENTS</p>
    <table>
      <tr><td>Item 1A.</td><td>Risk Factors</td><td>12</td></tr>
      <tr><td>Item 1B.</td><td>Unresolved Staff Comments</td><td>30</td></tr>
      <tr><td>Item 7.</td><td>Management's Discussion</td><td>45</td></tr>
      <tr><td>Item 7A.</td><td>Quantitative Disclosures</td><td>60</td></tr>
    </table>
    <p>Item 1. Business</p><p>We make things.</p>
    <p>Item 1A. Risk Factors</p><p>{risk}</p>
    <p>Item 1B. Unresolved Staff Comments</p><p>None.</p>
    <p>Item 7. Management's Discussion and Analysis</p><p>{mda}</p>
    <p>Item 7A. Quantitative Disclosures</p><p>See note 5.</p>
    </body></html>"""


def test_section_extraction_skips_the_table_of_contents():
    """First-match extraction returns the TOC row, about 30 characters, and
    reports success. Retrieval then has nothing to find.
    """
    from chartgen.ingest.sections import extract_sections

    from chartgen.ingest.sections import MIN_SECTION_CHARS

    risk = "Our business faces substantial risks. " * 400   # ~14.8k chars
    mda = "Revenue increased due to higher volumes. " * 400  # ~16.4k chars
    result = extract_sections(_fake_10k(risk, mda))

    assert set(result["sections"]) == {"item1a", "item7"}
    # The TOC row for each item is about 30 characters. The extracted body must
    # be orders of magnitude larger, not merely past the minimum threshold.
    for key, source in (("item1a", risk), ("item7", mda)):
        extracted = result["sections"][key].char_len
        assert extracted > MIN_SECTION_CHARS
        assert extracted > 0.9 * len(source), (
            f"{key}: extracted {extracted} chars from a {len(source)}-char "
            f"section, so a prefix was truncated"
        )
        assert extracted > 100 * 30, f"{key}: looks like the table-of-contents row"


def test_html_to_text_separates_block_elements():
    """text_content() concatenates across elements, gluing the last word of one
    block to the first of the next ("Risk FactorsOur business"). Those words
    become untokenizable and unretrievable.
    """
    from chartgen.ingest.sections import html_to_text

    text = html_to_text("<p>Risk Factors</p><p>Our business faces risks.</p>")
    assert "FactorsOur" not in text
    assert "Risk Factors" in text
    assert "Our business" in text


def test_section_extraction_falls_through_missing_end_marker():
    from chartgen.ingest.sections import extract_sections

    risk = "Risk text. " * 400
    html = _fake_10k(risk, "MD&A text. " * 400).replace(
        "<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>",
        "<p>Item 2. Properties</p><p>Offices.</p>",
    )
    assert "item1a" in extract_sections(html)["sections"]


def test_incorporation_by_reference_is_a_miss_not_a_tiny_section():
    from chartgen.ingest.sections import extract_sections

    html = _fake_10k(
        "Risk text. " * 400,
        "The information required by this Item is incorporated by reference.",
    )
    result = extract_sections(html)
    assert "item7" not in result["sections"]
    assert "item7" in result["misses"]


# ---------------------------------------------------------------------------
# 4. Chunking must never exceed the embedding context
# ---------------------------------------------------------------------------


def test_no_chunk_exceeds_the_token_budget():
    """bge truncates silently past 512 tokens. An over-long chunk loses its tail
    with no error, and the lost text is unretrievable.
    """
    from chartgen.ingest.chunking import ApproxTokenCounter, chunk_text

    counter = ApproxTokenCounter()
    text = " ".join(f"Sentence number {i} with some additional words." for i in range(600))
    for chunk in chunk_text(text, 512, 64, counter):
        assert chunk.token_count <= 512


def test_single_enormous_sentence_is_split():
    from chartgen.ingest.chunking import ApproxTokenCounter, chunk_text

    chunks = chunk_text(("word " * 4000).strip(), 512, 64, ApproxTokenCounter())
    assert len(chunks) > 1
    assert all(c.token_count <= 512 for c in chunks)
    assert any(c.split_mid_sentence for c in chunks)


def test_overlap_must_be_smaller_than_the_budget():
    from chartgen.ingest.chunking import ApproxTokenCounter, chunk_text

    with pytest.raises(ValueError):
        chunk_text("a b c", 64, 64, ApproxTokenCounter())


# ---------------------------------------------------------------------------
# 5. Chart encodings
# ---------------------------------------------------------------------------


def test_x_axis_is_never_a_constant_column():
    """A constant x stacks every mark on one position. The case that bites is a
    cross-company ranking for one year: it HAS a fiscal_year column, so a
    preferred-name shortcut picks it and collapses the companies into one bar.
    """
    from chartgen.orchestrate.chartspec import build_chart_spec

    rows = [
        {"ticker": "AAPL", "fiscal_year": 2024, "value": 391.0, "unit": "USD"},
        {"ticker": "MSFT", "fiscal_year": 2024, "value": 245.0, "unit": "USD"},
        {"ticker": "NVDA", "fiscal_year": 2024, "value": 60.0, "unit": "USD"},
    ]
    spec = build_chart_spec(rows, "Which company had the highest revenue in 2024?")
    assert spec.x == "ticker"
    assert spec.mark == "bar"


def test_single_row_keeps_its_label():
    """With one row every column is 'constant', but the label is still the only
    thing identifying the value, so it must survive.
    """
    from chartgen.orchestrate.chartspec import build_chart_spec

    spec = build_chart_spec([{"ticker": "AAPL", "fiscal_year": 2023, "value": 383.0}])
    assert spec.x is not None


def test_fiscal_year_is_ordinal_not_quantitative():
    """A quantitative year axis renders gridlines at 2017.5."""
    from chartgen.orchestrate.chartspec import profile_columns

    cols = {c.name: c for c in profile_columns(
        [{"fiscal_year": y, "value": float(y)} for y in range(2020, 2025)]
    )}
    assert cols["fiscal_year"].vega_type == "ordinal"
    assert cols["value"].vega_type == "quantitative"


def test_line_mark_rejected_for_categorical_x():
    """A line across companies draws a trend between unrelated entities. That is
    a false claim about the data, not a styling preference, so a model
    suggesting it must be overridden.
    """
    from chartgen.orchestrate.chartspec import build_chart_spec, mark_is_compatible, profile_columns, choose_encodings

    rows = [{"ticker": t, "value": v} for t, v in [("AAPL", 3.0), ("MSFT", 2.0), ("NVDA", 1.0)]]
    x = choose_encodings(profile_columns(rows), len(rows))["x"]
    assert mark_is_compatible("bar", x, 3) is True
    assert mark_is_compatible("line", x, 3) is False

    class SuggestsLine:
        name = "fake"

        def generate(self, system, user, max_new_tokens=120):
            return '{"mark": "line", "title": "t"}'

    spec = build_chart_spec(rows, "compare", SuggestsLine())
    assert spec.mark == "bar"
    assert any("line" in w for w in spec.warnings)


def test_encoding_never_references_a_missing_field():
    from chartgen.orchestrate.chartspec import build_chart_spec, validate_spec

    rows = [{"fiscal_year": y, "ticker": t, "value": 1.0}
            for t in ("AAPL", "MSFT") for y in (2022, 2023, 2024)]
    spec = build_chart_spec(rows, "compare")
    assert validate_spec(spec.spec) == []


# ---------------------------------------------------------------------------
# 6. Narration grounding
# ---------------------------------------------------------------------------


def test_grounding_lint_sees_magnitude_suffixes():
    """The narration prompt asks for "$391.0B". A lint that parses "391.0" and
    then skips values under 1000 is blind to exactly the format it asked for,
    and reports grounded=True for every invented figure.
    """
    from chartgen.orchestrate.narrate import check_grounding, summarize_series

    rows = [{"fiscal_year": 2023, "value": 408e9}, {"fiscal_year": 2024, "value": 412.9e9}]
    summary = summarize_series(rows, "fiscal_year", "value")

    ok, flagged = check_grounding(
        "Revenue rose from $408.0B to $412.9B, a gain of $4.9B.", rows, summary)
    assert ok, flagged

    ok, flagged = check_grounding(
        "Revenue rose to $412.9B, driven by $57.2B of iPhone sales.", rows, summary)
    assert not ok
    assert "57.2B" in flagged


def test_grounding_lint_allows_derived_ranking_figures():
    """The spread and ratio of a ranking are computed, not invented. A lint with
    a hardcoded key list only knows the time-series shape and falsely flags them.
    """
    from chartgen.orchestrate.narrate import check_grounding, summarize_series

    rows = [{"ticker": "AAPL", "value": 412.9e9},
            {"ticker": "MSFT", "value": 310.8e9},
            {"ticker": "NVDA", "value": 111.0e9}]
    summary = summarize_series(rows, "ticker", "value", ordered=False)
    ok, flagged = check_grounding(
        "AAPL at 412.9B leads NVDA at 111.0B, a spread of 301.9B and 3.72x.",
        rows, summary)
    assert ok, flagged


def test_categorical_summary_reports_a_ranking_not_a_trend():
    """"Revenue fell 73% from Apple to NVIDIA" is arithmetically correct, fully
    grounded, and describes a trend that does not exist. The prompt must not
    contain the premise.
    """
    from chartgen.orchestrate.narrate import render_data_block, summarize_series

    rows = [{"ticker": "AAPL", "value": 412.9e9}, {"ticker": "NVDA", "value": 111.0e9}]
    summary = summarize_series(rows, "ticker", "value", ordered=False)
    assert summary["kind"] == "ranking"
    assert "change" not in summary
    assert "direction" not in summary

    block = render_data_block(rows, "ticker", "value", "USD", ordered=False)
    assert "NOT a time series" in block
    assert "Highest" in block

    ordered = summarize_series(
        [{"fiscal_year": 2023, "value": 1.0}, {"fiscal_year": 2024, "value": 2.0}],
        "fiscal_year", "value", ordered=True)
    assert ordered["kind"] == "series"
    assert "direction" in ordered


def test_mid_series_peak_is_flagged():
    from chartgen.orchestrate.narrate import summarize_series

    rows = [{"y": y, "value": v} for y, v in
            [(2020, 1.0), (2021, 5.0), (2022, 9.0), (2023, 4.0), (2024, 2.0)]]
    assert summarize_series(rows, "y", "value")["peaked_mid_series"] is True


# ---------------------------------------------------------------------------
# 7. Metrics zero-division conventions
# ---------------------------------------------------------------------------


def test_precision_is_zero_for_a_class_with_support_that_is_never_predicted():
    """sklearn's zero_division=1.0 would score this 1.0, inflating macro
    precision for precisely the failure this project is likeliest to hit: a
    router that never predicts HYBRID.
    """
    from chartgen.eval.metrics import classify_report

    y_true = [1, 1, 1, 2, 0, 0, 1, 2, 2, 2]
    y_pred = [0, 2, 2, 0, 0, 0, 2, 0, 0, 0]
    report = classify_report(y_true, y_pred)
    textual = next(c for c in report.per_class if c.label == "textual")
    assert textual.support == 4
    assert textual.precision == 0.0


def test_absent_class_is_vacuously_perfect_and_flagged_by_support():
    from chartgen.eval.metrics import classify_report

    report = classify_report([0, 0, 1, 1], [0, 0, 1, 1])
    hybrid = next(c for c in report.per_class if c.label == "hybrid")
    assert (hybrid.support, hybrid.precision, hybrid.recall, hybrid.f1) == (0, 1.0, 1.0, 1.0)
    assert report.balanced_accuracy == pytest.approx(1.0)


def test_metrics_agree_with_sklearn_when_no_class_is_degenerate():
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    from chartgen.eval.metrics import classify_report

    rng = np.random.default_rng(0)
    checked = 0
    while checked < 40:
        n = int(rng.integers(12, 60))
        y_true = rng.integers(0, 3, size=n)
        y_pred = rng.integers(0, 3, size=n)
        if len(set(y_true.tolist())) < 3 or len(set(y_pred.tolist())) < 3:
            continue
        checked += 1
        report = classify_report(y_true, y_pred)
        assert report.accuracy == pytest.approx(accuracy_score(y_true, y_pred))
        assert report.macro_f1 == pytest.approx(
            f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2]))
        assert report.balanced_accuracy == pytest.approx(
            balanced_accuracy_score(y_true, y_pred))


# ---------------------------------------------------------------------------
# 8. SQL validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sql", [
    "SELECT ticker, value FROM v_annual_metrics WHERE metric='revenue'",
    "```sql\nSELECT * FROM v_annual_metrics LIMIT 10\n```",
    "WITH r AS (SELECT * FROM v_annual_metrics) SELECT ticker FROM r",
    "SELECT a.ticker FROM v_annual_metrics a JOIN companies c ON c.cik=a.cik",
    "SELECT * FROM companies WHERE name='Delete Industries Inc'",
    "-- a comment\nSELECT ticker FROM v_annual_metrics",
    "I will query the metrics view.\nSELECT ticker FROM v_annual_metrics",
])
def test_valid_sql_is_accepted(sql):
    from chartgen.db.safe_sql import validate_sql

    assert validate_sql(sql, row_limit=500).sql


@pytest.mark.parametrize("sql", [
    "INSERT INTO companies VALUES ('x','y')",
    "SELECT 1 FROM v_annual_metrics; DROP TABLE companies",
    "SELECT * INTO evil FROM v_annual_metrics",
    "SELECT * FROM facts",
    "SELECT * FROM pg_user",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT pg_sleep(100) FROM v_annual_metrics",
    "SET ROLE postgres",
    "SELECT 1 FROM v_annual_metrics /* hide */ ; DELETE FROM companies",
    "UPDATE facts SET value=0",
    "I cannot answer that question.",
    "   ",
    "SELECT 1 FROM v_annual_metrics /* a /* b */ c */ ; TRUNCATE facts",
])
def test_unsafe_sql_is_rejected(sql):
    from chartgen.db.safe_sql import UnsafeSQL, validate_sql

    with pytest.raises(UnsafeSQL):
        validate_sql(sql, row_limit=500)


def test_comment_stripper_preserves_string_literals():
    from chartgen.db.safe_sql import strip_sql_comments

    assert "-- not a comment" in strip_sql_comments(
        "SELECT '-- not a comment' FROM v_annual_metrics")
    assert "it''s fine" in strip_sql_comments("SELECT 'it''s fine' FROM v_annual_metrics")


def test_missing_limit_is_appended_and_oversized_limit_reduced():
    from chartgen.db.safe_sql import validate_sql

    appended = validate_sql("SELECT 1 FROM v_annual_metrics", row_limit=500)
    assert "LIMIT 500" in appended.sql
    assert appended.limit_applied == 500

    reduced = validate_sql("SELECT 1 FROM v_annual_metrics LIMIT 99999", row_limit=500)
    assert "LIMIT 500" in reduced.sql

    kept = validate_sql("SELECT 1 FROM v_annual_metrics LIMIT 10", row_limit=500)
    assert "LIMIT 10" in kept.sql
    assert kept.limit_applied is None


# ---------------------------------------------------------------------------
# 9. The convergence gate must actually fail
# ---------------------------------------------------------------------------


def test_convergence_gate_fails_on_degenerate_features():
    """A gate that cannot fail is decoration. All-zero features carry no signal,
    so a linear head cannot memorise 50 examples.
    """
    from chartgen.router.train import convergence_gate

    X = np.zeros((120, 32))
    y = np.tile([0, 1, 2], 40)
    result = convergence_gate(X, y, n_examples=50)
    assert result.passed is False
    assert "gate FAILED" in result.message
    # The message must say what to check, not just that it failed.
    assert "labels aligned" in result.message


def test_convergence_gate_passes_on_separable_features():
    from chartgen.router.train import convergence_gate

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 40))
    y = np.argmax(X @ rng.normal(size=(40, 3)), axis=1)
    result = convergence_gate(X, y, n_examples=50, lr=1e-2, max_epochs=800)
    assert result.passed is True
    assert result.train_accuracy >= 0.98


# ---------------------------------------------------------------------------
# 10. Multi-seed statistics
# ---------------------------------------------------------------------------


def test_confidence_interval_uses_t_not_normal_at_five_seeds():
    """At n=5 the t critical value is 2.776, 42% wider than 1.96. Using the
    normal approximation understates the interval enough to change conclusions.
    """
    from chartgen.experiment.seeds import summarize_values, t_critical_95

    assert t_critical_95(4) == pytest.approx(2.776)
    stat = summarize_values("acc", [0.79, 0.83, 0.75, 0.81, 0.78])
    assert stat.n == 5
    assert stat.half_width == pytest.approx(2.776 * stat.sem)


def test_paired_comparison_detects_a_difference_marginal_means_cannot():
    """Seed-to-seed variance on a template-disjoint split is large and shared.
    Comparing marginal means buries a real difference under common noise.
    """
    from chartgen.experiment.seeds import compare_paired, run_seeds

    def arm(offset: float):
        def run(seed: int) -> dict:
            shared = np.random.default_rng(seed).normal(0, 0.08)
            return {"accuracy": 0.80 + shared + offset}
        return run

    a = run_seeds(arm(0.015), seeds=range(5))
    b = run_seeds(arm(0.0), seeds=range(5))
    # Marginal intervals overlap heavily...
    assert a.get("accuracy").ci95_lo < b.get("accuracy").mean
    # ...but the paired test resolves it.
    comparison = compare_paired(a, b, "accuracy", "A", "B")
    assert comparison.significant
    assert comparison.mean_diff == pytest.approx(0.015, abs=1e-6)
    assert comparison.n_wins_a == 5


def test_one_failing_seed_does_not_discard_the_others():
    from chartgen.experiment.seeds import run_seeds

    def run(seed: int) -> dict:
        if seed == 2:
            raise ValueError("boom")
        return {"accuracy": 0.8}

    agg = run_seeds(run, seeds=[0, 1, 2, 3, 4])
    assert len(agg.per_seed) == 4
    assert len(agg.failures) == 1
    assert agg.get("accuracy").n == 4


# ---------------------------------------------------------------------------
# 11. Deadline policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("when,expected_hour", [
    ("2026-11-07 02:00", 10),  # Saturday -> weekend cutoff
    ("2026-11-08 02:00", 10),  # Sunday
    ("2026-11-09 02:00", 8),   # Monday -> weekday cutoff
    ("2026-11-06 23:00", 10),  # Friday night -> Saturday's cutoff
])
def test_deadline_uses_the_cutoff_days_own_rule(when, expected_hour):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from chartgen.experiment.deadline import Deadline

    tz = ZoneInfo("America/Los_Angeles")
    now = datetime.strptime(when, "%Y-%m-%d %H:%M").replace(tzinfo=tz)
    deadline = Deadline.from_policy(now=now)
    assert deadline.stop_at.hour == expected_hour
    assert deadline.stop_at > now


def test_would_exceed_applies_a_safety_factor():
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from chartgen.experiment.deadline import Deadline

    tz = ZoneInfo("America/Los_Angeles")
    deadline = Deadline(stop_at=datetime.now(tz) + timedelta(hours=6),
                        tz="America/Los_Angeles", reason="test")
    assert deadline.would_exceed(3 * 3600) is False
    assert deadline.would_exceed(6 * 3600) is True


# ---------------------------------------------------------------------------
# 12. Feature cache keys
# ---------------------------------------------------------------------------


def test_cache_key_depends_on_the_exact_question_list():
    """A bank built for one dataset must never be served to another. A row-count
    check would not catch a reordering or a one-word change.
    """
    from chartgen.router.cache import cache_key, questions_fingerprint
    from chartgen.router.features import HashedFeatureConfig, HashedFeatures

    extractor = HashedFeatures(HashedFeatureConfig(dim=32))
    a = ["what was revenue", "what risks are cited"]
    assert cache_key(extractor, a) != cache_key(extractor, list(reversed(a)))
    assert cache_key(extractor, a) != cache_key(extractor, ["what was revenue", "other"])
    assert questions_fingerprint(a) == questions_fingerprint(list(a))


def test_cache_key_depends_on_the_extractor_config():
    from chartgen.router.cache import cache_key
    from chartgen.router.features import HashedFeatureConfig, HashedFeatures

    questions = ["a b c"]
    small = HashedFeatures(HashedFeatureConfig(dim=32))
    large = HashedFeatures(HashedFeatureConfig(dim=64))
    assert cache_key(small, questions) != cache_key(large, questions)


def test_feature_bank_rejects_an_unknown_question():
    from chartgen.router.arms import FeatureBank

    bank = FeatureBank(questions=["a", "b"],
                       all_layers=np.zeros((2, 2, 4), dtype=np.float32),
                       extractor_name="test")
    with pytest.raises(KeyError):
        bank.subset(["a", "missing"])

# ---------------------------------------------------------------------------
# 13. transformers renamed the dtype keyword
# ---------------------------------------------------------------------------


def test_dtype_keyword_follows_the_transformers_major_version():
    """transformers 5.x removed `torch_dtype` in favour of `dtype`.

    The two failure modes are asymmetric, which is why this is a version check
    rather than a try/except on TypeError:

      torch_dtype -> 5.x : raises, loud, obvious
      dtype       -> 4.4x: absorbed by **kwargs and IGNORED, so the model loads
                           in float32 instead of bfloat16. Double the memory,
                           half the speed, no error.

    A node installs whatever is current, so this is not hypothetical: the first
    real install picked up transformers 5.22.1 against code written for 4.45.
    """
    import importlib
    import sys
    import types

    for version, expected in (("5.22.1", "dtype"),
                              ("5.0.0", "dtype"),
                              ("4.56.0", "torch_dtype"),
                              ("4.45.2", "torch_dtype")):
        for name in list(sys.modules):
            if name.startswith("chartgen.compat") or name == "transformers":
                del sys.modules[name]
        fake = types.ModuleType("transformers")
        fake.__version__ = version
        sys.modules["transformers"] = fake

        compat = importlib.import_module("chartgen.compat")
        assert compat.dtype_kwarg() == expected, (version, compat.dtype_kwarg())

        # and the wrapper must forward under that name, not both
        class Loader:
            @staticmethod
            def from_pretrained(name, **kwargs):
                return sorted(kwargs)

        forwarded = compat.from_pretrained(Loader, "m", dtype="bf16", trust_remote_code=False)
        assert expected in forwarded
        other = "torch_dtype" if expected == "dtype" else "dtype"
        assert other not in forwarded

    for name in list(sys.modules):
        if name.startswith("chartgen.compat") or name == "transformers":
            del sys.modules[name]


def test_dtype_none_is_not_forwarded_at_all():
    """dtype=None must let transformers pick, not pass an explicit None."""
    import chartgen.compat as compat

    class Loader:
        @staticmethod
        def from_pretrained(name, **kwargs):
            return kwargs

    assert compat.from_pretrained(Loader, "m", dtype=None) == {}
    assert "dtype" not in compat.from_pretrained(Loader, "m")


# ---------------------------------------------------------------------------
# 15. Split composition variance on the contrastive subset
# ---------------------------------------------------------------------------
#
# template_disjoint holds out templates per LABEL, so the difficulty mix in dev
# was left to the draw. Measured over five seeds the contrastive dev subset came
# out at 60, 17, 59, 33 and 59 examples -- on seed 1 the contrastive accuracy was
# being read off 17 examples, where one example is 5.9 points.
#
# This was not a crash and not a NaN. It showed up as every paired comparison on
# acc_contrastive returning an interval that spanned zero, which reads as "no
# effect" and is indistinguishable from there genuinely being no effect. Three
# claims were made and retracted off the back of it.


def _difficulty_counts(rows):
    from collections import Counter
    return Counter(r.difficulty for r in rows)


def test_template_disjoint_draw_order_is_unchanged_by_the_refactor():
    """The label-only strategy must produce byte-identical splits.

    _template_holdout_split was factored out of template_disjoint_split to add
    the balanced variant. If that refactor perturbed the rng consumption order
    by even one call, every record already in artifacts/runs/ would silently
    stop being reproducible while still looking perfectly valid.
    """
    import random
    from collections import defaultdict

    from chartgen.router.datagen import generate
    from chartgen.router.splits import template_disjoint_split

    def pre_refactor(examples, dev_fraction, seed):
        rng = random.Random(seed)
        tbl = defaultdict(list)
        for e in examples:
            if e.template_id not in tbl[e.label]:
                tbl[e.label].append(e.template_id)
        held = set()
        for label in sorted(tbl):
            tpls = sorted(tbl[label])
            rng.shuffle(tpls)
            held.update(tpls[: max(1, round(len(tpls) * dev_fraction))])
        train = [e for e in examples if e.template_id not in held]
        dev = [e for e in examples if e.template_id in held]
        rng.shuffle(train)
        rng.shuffle(dev)
        return train, dev

    examples = generate(40)
    for seed in range(8):
        want_train, want_dev = pre_refactor(examples, 0.2, seed)
        got = template_disjoint_split(examples, 0.2, seed)
        assert [e.question for e in got.train] == [e.question for e in want_train]
        assert [e.question for e in got.dev] == [e.question for e in want_dev]


def test_balanced_split_holds_the_difficulty_mix_constant():
    """The balanced split must put the same difficulty mix in dev every seed.

    The unbalanced one varies it by a factor of three, which is what drowned the
    contrastive comparisons.
    """
    from chartgen.router.datagen import generate
    from chartgen.router.splits import (template_disjoint_balanced_split,
                                        template_disjoint_split)

    examples = generate(200)

    balanced, unbalanced = [], []
    for seed in range(10):
        b = template_disjoint_balanced_split(examples, 0.2, seed)
        u = template_disjoint_split(examples, 0.2, seed)
        balanced.append(_difficulty_counts(b.dev)["contrastive"])
        unbalanced.append(_difficulty_counts(u.dev)["contrastive"])

    # Relative, not absolute. An absolute bound here was calibrated to a
    # 73-template corpus and broke the moment 20 templates were added, because
    # more (label, difficulty) cells each round their holdout independently.
    # What matters is that the variation is small compared with the subset, not
    # that it is below some literal.
    spread = max(balanced) - min(balanced)
    mean = sum(balanced) / len(balanced)
    assert spread <= 0.15 * mean, (
        f"balanced split varies by {spread} on a mean of {mean:.1f}: {balanced}"
    )
    # And it must be a large improvement, not merely stable at some size. The
    # unbalanced split measured 17 to 60 on the original corpus.
    unbalanced_spread = max(unbalanced) - min(unbalanced)
    assert spread * 3 < unbalanced_spread, (
        f"balanced spread {spread} vs unbalanced {unbalanced_spread}: "
        f"not enough of an improvement to be worth the separate strategy"
    )
    # Every seed must have enough contrastive examples to mean something.
    assert min(balanced) >= 20, f"contrastive subset too small: {balanced}"


def test_balanced_split_keeps_every_label_in_dev():
    """Stratifying on two keys must not starve a label out of dev.

    (label, difficulty) cells are small -- numeric/contrastive has 6 templates --
    so a naive holdout fraction could round one to zero.
    """
    from chartgen.router.datagen import generate
    from chartgen.router.splits import template_disjoint_balanced_split

    examples = generate(200)
    labels = {e.label for e in examples}
    difficulties = {e.difficulty for e in examples}

    for seed in range(10):
        split = template_disjoint_balanced_split(examples, 0.2, seed)
        assert {e.label for e in split.dev} == labels
        assert {e.difficulty for e in split.dev} == difficulties
        assert {e.label for e in split.train} == labels


def test_balanced_split_still_has_no_template_leak():
    """The whole point of template-disjoint splitting survives stratification."""
    from chartgen.router.datagen import generate
    from chartgen.router.splits import template_disjoint_balanced_split

    examples = generate(100)
    for seed in range(8):
        split = template_disjoint_balanced_split(examples, 0.2, seed)
        assert not ({e.template_id for e in split.train}
                    & {e.template_id for e in split.dev})


def test_make_split_dispatches_and_rejects_unknown_strategies():
    """A typo'd strategy name must raise, not silently fall back to random."""
    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split

    examples = generate(40)
    for name in ("random", "template_disjoint", "template_disjoint_balanced"):
        assert make_split(examples, name, 0.2, 0).strategy in (name, "random")

    with pytest.raises(ValueError, match="unknown split strategy"):
        make_split(examples, "template_disjoint_blanced", 0.2, 0)


# ---------------------------------------------------------------------------
# 16. Nothing identified which question corpus produced a number
# ---------------------------------------------------------------------------
#
# index.csv recorded arm, layer, split, n_train and seed -- the entire model
# configuration and nothing at all about the data. Adding a single template
# changes every generated question, so it changes every accuracy, while the rows
# go on sitting in the same table looking like a sequence of results.
#
# This is the split-composition defect again but harder to see: a split at least
# appears as a column. The fix is a content hash of the template set and the slot
# vocabulary, recorded in every run record, surfaced in index.csv, and enforced
# by scripts/compare.py.


def test_corpus_fingerprint_is_stable_and_order_independent():
    """Reordering the template tuples must not read as a different corpus.

    If it did, every cosmetic reshuffle of datagen.py would invalidate the whole
    registry and the check would be worse than no check -- people turn off a
    guard that cries wolf.
    """
    from chartgen.router import datagen
    from chartgen.router.datagen import corpus_fingerprint

    first = corpus_fingerprint()
    assert corpus_fingerprint() == first

    original = datagen.TEMPLATES
    try:
        datagen.TEMPLATES = tuple(reversed(original))
        assert corpus_fingerprint()["templates"] == first["templates"]
    finally:
        datagen.TEMPLATES = original


def test_corpus_fingerprint_detects_a_single_added_template():
    """One added template must change the hash. This is the whole point."""
    import dataclasses

    from chartgen.router import datagen
    from chartgen.router.datagen import Template, corpus_fingerprint
    from chartgen.router.labels import RouteLabel

    before = corpus_fingerprint()
    original = datagen.TEMPLATES
    try:
        datagen.TEMPLATES = original + (
            Template("probe_added", RouteLabel.NUMERIC, "probe {metric}",
                     "contrastive", "test only"),
        )
        after = corpus_fingerprint()
        assert after["corpus"] != before["corpus"]
        assert after["n_templates"] == before["n_templates"] + 1

        # An edited pattern must also register, not just a changed count.
        datagen.TEMPLATES = (
            dataclasses.replace(original[0], pattern=original[0].pattern + " ?"),
        ) + original[1:]
        edited = corpus_fingerprint()
        assert edited["templates"] != before["templates"]
        assert edited["n_templates"] == before["n_templates"]
    finally:
        datagen.TEMPLATES = original


def test_corpus_fingerprint_separates_vocabulary_from_templates():
    """A vocabulary change must move the corpus hash but not the template hash.

    Vocabulary.from_db output grows as filings are ingested, which changes the
    questions. Hashing the two separately is what lets a mismatch report say
    which one moved.
    """
    import dataclasses

    from chartgen.router.datagen import Vocabulary, corpus_fingerprint

    base = Vocabulary.default()
    bigger = dataclasses.replace(base, companies=base.companies + ("Palantir",))

    a, b = corpus_fingerprint(base), corpus_fingerprint(bigger)
    assert a["vocab"] != b["vocab"]
    assert a["corpus"] != b["corpus"]
    assert a["templates"] == b["templates"]


def test_corpus_fingerprint_cell_keys_match_summarize():
    """Cell keys must read 'numeric/easy', not 'RouteLabel.NUMERIC/easy'.

    RouteLabel is a str Enum, so str() on it gives the repr. summarize() goes
    through Example.label which is already a plain string, so without .value the
    two reports would use different key spellings for the same cells and could
    not be read side by side.
    """
    from chartgen.router.datagen import corpus_fingerprint

    cells = corpus_fingerprint()["template_cells"]
    assert cells, "no template cells reported"
    for key in cells:
        assert "RouteLabel" not in key, f"enum repr leaked into cell key: {key}"
        label, _, difficulty = key.partition("/")
        assert label in {"numeric", "textual", "hybrid"}, key
        assert difficulty in {"easy", "contrastive"}, key


def test_index_row_carries_pooling_and_corpus():
    """pooling was an axis that never reached index.csv.

    pooling_sweep varied it across three values, so three rows that differed
    only by pooling were indistinguishable in the index.
    """
    from chartgen.experiment.registry import INDEX_COLUMNS, RunRecord
    from chartgen.router.datagen import corpus_fingerprint

    for column in ("pooling", "corpus", "n_templates"):
        assert column in INDEX_COLUMNS, f"{column} missing from INDEX_COLUMNS"

    record = RunRecord(
        experiment="e",
        config={"arm": "decoder", "layer": 28, "pooling": "mean"},
        metrics={"accuracy": 0.9},
        environment={"corpus": corpus_fingerprint()},
    )
    row = record.index_row()
    assert row["pooling"] == "mean"
    assert row["corpus"] == corpus_fingerprint()["corpus"]
    # Read the count from the fingerprint rather than hardcoding it. A literal
    # here fails every time a template is legitimately added, which trains
    # people to edit the test instead of reading it.
    assert row["n_templates"] == corpus_fingerprint()["n_templates"]

    # A record created without an explicit environment must still be
    # fingerprinted: __post_init__ fills it from environment_snapshot(), so the
    # guard cannot be forgotten at a call site.
    auto = RunRecord(experiment="e", config={"arm": "decoder"}, metrics={})
    assert auto.index_row()["corpus"] == corpus_fingerprint()["corpus"]

    # A record LOADED FROM DISK that predates the fingerprint has a non-empty
    # environment with no corpus key. That must give an empty cell -- not a
    # raise, and not a fabricated corpus, which would let it be compared
    # against records it is not comparable with.
    legacy = RunRecord(
        experiment="e", config={"arm": "decoder"}, metrics={},
        environment={"python": "3.11.0", "git_commit": "abc123"},
    )
    assert legacy.index_row()["corpus"] == ""
    assert legacy.index_row()["pooling"] == ""


# ---------------------------------------------------------------------------
# 17. The `pooling` axis was silently ignored on the encoder arm
# ---------------------------------------------------------------------------
#
# _build_extractor hardcoded pooling="cls" in the encoder branch, so --pooling
# and the `pooling` sweep axis had no effect there. arm_pooling ran
# encoder x {last, mean} and wrote two records with different config_ids whose
# metrics agreed to sixteen decimal places.
#
# It was caught only because two adjacent rows in index.csv happened to be the
# duplicate pair. Had they sorted apart, the sweep would have produced four
# duplicated encoder configs reported as eight independent results, and a
# "pooling makes no difference to the encoder" conclusion that was really
# "pooling was never applied to the encoder".
#
# The hardcode had a real motive: --pooling defaulted to "last", and an encoder
# honouring that default would silently degrade bge, which is trained for CLS.
# The fix is a per-arm default (ARM_DEFAULT_POOLING) with --pooling defaulting
# to None, so an explicit value is always honoured and an omitted one resolves
# correctly per arm.


def _capture_requested_pooling(arm, pooling):
    """What pooling _build_extractor asks for, without loading any weights.

    Patches and restores by hand rather than using pytest's monkeypatch, so
    these run under the bundled runner too. A test that silently skips outside
    pytest is not protecting anything.
    """
    import argparse

    from chartgen import cli
    from chartgen.router import features

    seen = {}

    class FakeExtractor:
        def __init__(self, kind, **kw):
            self.kind, self.kw = kind, kw

        @property
        def name(self):
            return f"{self.kind}:{self.kw.get('pooling')}"

    def fake_build_extractor(kind, **kw):
        seen["pooling"] = kw.get("pooling")
        return FakeExtractor(kind, **kw)

    class FakeSettings:
        router_decoder = "Qwen/Qwen2.5-1.5B"
        embed_model = "BAAI/bge-base-en-v1.5"

        def resolve_device(self):
            return "cpu"

    real = features.build_extractor
    features.build_extractor = fake_build_extractor
    try:
        args = argparse.Namespace(arm=arm, pooling=pooling, model=None,
                                  batch_size=16, hashed_dim=1536, hashed_layers=28)
        cli._build_extractor(args, FakeSettings())
    finally:
        features.build_extractor = real
    return seen.get("pooling")


def test_explicit_pooling_is_honoured_on_every_arm():
    """An explicitly requested pooling must reach the extractor on both arms.

    Sweeping pooling on the encoder is a legitimate experiment. Overriding it
    makes the axis a no-op and turns duplicate configs into duplicate results.
    """
    for arm in ("decoder", "encoder"):
        for pooling in ("last", "mean", "max", "cls"):
            got = _capture_requested_pooling(arm, pooling)
            assert got == pooling, (
                f"{arm} arm ignored pooling={pooling!r} and used {got!r}"
            )


def test_omitted_pooling_resolves_to_the_arms_own_default():
    """pooling=None must resolve per arm, not to one shared value.

    A shared default of "last" cripples bge; a shared default of "cls" cripples
    a causal LM, which has no CLS position at all.
    """
    from chartgen.cli import ARM_DEFAULT_POOLING

    assert ARM_DEFAULT_POOLING["decoder"] == "last"
    assert ARM_DEFAULT_POOLING["encoder"] == "cls"
    for arm, expected in (("decoder", "last"), ("encoder", "cls")):
        assert _capture_requested_pooling(arm, None) == expected


def test_every_arm_pooling_pair_has_a_distinct_extractor_identity():
    """Distinct (arm, pooling) must give distinct extractor names.

    The feature cache keys off extractor.name, and the sweep's duplicate-axis
    guard compares identities. If two configurations collide on this name they
    share a cache entry and become one computation under two labels.
    """
    names = {}
    for arm in ("decoder", "encoder"):
        for pooling in ("last", "mean", "max", "cls"):
            key = f"{arm}:{_capture_requested_pooling(arm, pooling)}"
            assert key not in names, f"identity collision: {key} from {arm}/{pooling}"
            names[key] = (arm, pooling)
    assert len(names) == 8


# ---------------------------------------------------------------------------
# 18. Two templates shared an id
# ---------------------------------------------------------------------------
#
# Adding templates on 2026-11-02 reused txt_characterize and txt_mitigation,
# each already taken by a textual/easy template. Nothing raised.
#
# Why it matters beyond tidiness: template_disjoint splitting groups by
# template_id, so one id covering two templates makes them a single holdout
# unit. Those two collisions each spanned difficulty cells -- one easy, one
# contrastive -- so holding out the easy template dragged the contrastive one
# into dev with it, corrupting exactly the (label, difficulty) cell balance that
# template_disjoint_balanced_split exists to guarantee.
#
# The only signal was summarize() reporting templates_used (91) below
# templates_available (93), and nothing compared those two numbers.


def test_template_ids_are_unique():
    """Duplicate ids break template-disjoint holdout grouping."""
    from collections import Counter

    from chartgen.router.datagen import TEMPLATES

    counts = Counter(t.id for t in TEMPLATES)
    duplicates = {tid: n for tid, n in counts.items() if n > 1}
    assert not duplicates, f"duplicate template ids: {duplicates}"


def test_duplicate_template_ids_raise_at_import():
    """The guard must actually fire, not just exist.

    A guard nobody has seen fail is a guard that might not work.
    """
    import dataclasses

    from chartgen.router import datagen
    from chartgen.router.labels import RouteLabel

    original = datagen.TEMPLATES
    try:
        clash = dataclasses.replace(original[0], pattern="different text entirely")
        datagen.TEMPLATES = original + (clash,)
        try:
            datagen._assert_unique_template_ids()
        except AssertionError as exc:
            assert original[0].id in str(exc)
            # The message must show both colliding patterns, or the person
            # reading it cannot tell which definition to rename.
            assert "different text entirely" in str(exc)
        else:
            raise AssertionError("the uniqueness guard did not fire")
    finally:
        datagen.TEMPLATES = original


def test_every_template_id_is_actually_generated():
    """templates_used must equal templates_available.

    If a template never appears in the generated corpus it is dead weight that
    still changes the corpus fingerprint, and the likeliest cause is an id
    collision silently merging it with another.
    """
    from chartgen.router.datagen import generate, summarize

    for per_class in (100, 200):
        s = summarize(generate(per_class))
        assert s["templates_used"] == s["templates_available"], (
            f"per_class={per_class}: {s['templates_used']} of "
            f"{s['templates_available']} templates generated"
        )
        assert s["unique_questions"] == s["total"], "duplicate questions generated"


def test_balanced_split_keeps_contrastive_cells_measurable():
    """Each contrastive cell needs enough dev examples to mean anything.

    numeric/contrastive and textual/contrastive had 6 templates each, giving
    ~9 dev examples -- one example moved the score 11 points and no paired test
    on those cells could resolve anything. 20 templates were added to fix it.
    """
    from collections import Counter

    from chartgen.router.datagen import generate
    from chartgen.router.splits import template_disjoint_balanced_split

    examples = generate(200)
    sizes = {lab: [] for lab in ("numeric", "textual", "hybrid")}
    for seed in range(6):
        split = template_disjoint_balanced_split(examples, 0.2, seed)
        counts = Counter((str(e.label), e.difficulty) for e in split.dev)
        for lab in sizes:
            sizes[lab].append(counts.get((lab, "contrastive"), 0))

    for lab, observed in sizes.items():
        assert min(observed) >= 12, (
            f"{lab}/contrastive dev cell too small to measure: {observed}"
        )
        spread = max(observed) - min(observed)
        assert spread <= 4, f"{lab}/contrastive cell size unstable: {observed}"


# ---------------------------------------------------------------------------
# 19. Two different configs printed the same label
# ---------------------------------------------------------------------------
#
# varying_axes iterated each record's own config keys, so a key that some
# records lacked ENTIRELY never registered as varying: its value set came out as
# one entry and the key looked constant, when it was the only thing separating
# two groups of records. label_for then skipped absent keys outright.
#
# Concretely: arm_pooling_v2 was run twice, once before `per_class` was recorded
# in the config and once after. compare.py printed 48 rows under 24 distinct
# labels. The sort order between each pair was arbitrary, half the rows had no
# per-label metrics, and every --paired selector naming one of them was
# ambiguous -- so the ambiguity guard blocked the comparison without the table
# giving any clue why.


def test_varying_axes_treats_a_missing_key_as_a_difference():
    """A key absent from some records must count as varying."""
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "_cmp", pathlib.Path(__file__).parent.parent / "scripts" / "compare.py")
    cmp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp_mod)

    records = [
        {"config": {"arm": "decoder", "per_class": 200}},
        {"config": {"arm": "decoder"}},
    ]
    axes = cmp_mod.varying_axes(records)
    assert "per_class" in axes, (
        f"per_class present in one record and absent in the other must vary; got {axes}"
    )

    # And the labels built from those axes must differ.
    labels = [cmp_mod.label_for(r["config"], axes) for r in records]
    assert labels[0] != labels[1], f"labels collided: {labels}"
    assert cmp_mod.UNSET in labels[1]

    # A key genuinely constant across records must NOT be reported as an axis.
    same = [
        {"config": {"arm": "decoder", "per_class": 200}},
        {"config": {"arm": "decoder", "per_class": 200}},
    ]
    assert cmp_mod.varying_axes(same) == []


# ---------------------------------------------------------------------------
# 20. A consistent direction with a small magnitude was reported as "no effect"
# ---------------------------------------------------------------------------
#
# The paired comparison printed a t-interval on the mean difference and the raw
# win count, but tested only the interval. On arm_pooling_v2's acc_easy the
# encoder won 19 of 25 seeds -- a sign test rejects at p=0.0146 -- while the
# interval on the magnitude was [-0.0345, +0.0088] and the verdict read "no
# detectable difference".
#
# Both statements are true and they answer different questions: the direction is
# reliable, the size is small and variable. Reporting only the interval discards
# the direction; reporting only the sign test would dress a 1.3-point effect up
# as a finding. The tool now prints both.


def _sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial p at p=0.5 on DECIDED seeds, as compare.py does.

    Takes wins and losses, never wins and total. Deriving losses as
    total - wins charges every tie to one side, which is the defect below.
    """
    from math import comb

    decided = wins + losses
    if not decided:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(decided, i) for i in range(k + 1)) / (2 ** decided)
    return min(1.0, 2.0 * tail)


def test_sign_test_matches_known_binomial_values():
    """Guard the arithmetic against a normal approximation sneaking back in.

    Approximating gave 0.009 for 6/25 and 0.072 for 8/25, against exact values
    of 0.0146 and 0.1078. The second one crosses 0.05 -- the approximation would
    have reported a significant result where there is none.
    """
    assert abs(_sign_test_p(6, 19) - 0.0146) < 0.0005
    assert abs(_sign_test_p(8, 17) - 0.1078) < 0.0005
    assert _sign_test_p(6, 19) <= 0.05, "6 wins vs 19 losses must be significant"
    assert _sign_test_p(8, 17) > 0.05, "8 wins vs 17 losses must NOT be significant"

    # Symmetric: which arm is called A cannot change the p-value.
    for wins, losses in ((6, 19), (8, 17), (11, 14), (3, 7)):
        assert abs(_sign_test_p(wins, losses)
                   - _sign_test_p(losses, wins)) < 1e-12

    # Degenerate ends.
    assert _sign_test_p(12, 13) > 0.5
    assert _sign_test_p(0, 25) < 1e-6
    assert _sign_test_p(0, 0) == 1.0


def test_sign_test_and_interval_can_disagree():
    """The two tests must be able to disagree, or one of them is redundant.

    A difference that is tiny but almost always in the same direction is the
    case that motivated adding the sign test, so construct it and check the
    tool would report both halves.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    # Each seed has a large shared level and a small consistent offset: the
    # paired difference is always positive but small relative to seed spread.
    shared = rng.normal(0.9, 0.08, size=25)
    a = shared + 0.004
    b = shared
    diffs = a - b

    assert (diffs > 0).all(), "constructed case must be unanimous in direction"
    assert _sign_test_p(25, 0) <= 0.05

    # Unpaired intervals on each arm overlap heavily, which is the trap.
    def half_width(x):
        return 2.064 * float(np.std(x, ddof=1)) / len(x) ** 0.5

    assert abs(float(np.mean(a)) - float(np.mean(b))) < half_width(a), (
        "the arms' own intervals should overlap, otherwise the example is not "
        "demonstrating the disagreement"
    )


def test_ties_are_excluded_from_the_sign_test():
    """A tie carries no directional information and must not count as a loss.

    acc_contrastive_textual had the decoder at 0.9925, so most seeds tied at
    1.0. Deriving losses as n_pairs - n_wins_a charged all of them against the
    decoder: 9 wins vs 16 "losses" (p=0.230, reported as chance) instead of 9
    wins vs 1 real loss (p=0.021, a real effect). The paired interval said
    +0.1813 [+0.0764, +0.2863] throughout, so the two halves of the report
    contradicted each other and the arithmetic was the reason.
    """
    from chartgen.experiment.seeds import SeedAggregate, compare_paired

    # 9 decoder wins, 1 decoder loss, 15 ties at ceiling.
    a_vals, b_vals = {}, {}
    for s in range(9):
        a_vals[s], b_vals[s] = 1.0, 0.8
    a_vals[9], b_vals[9] = 0.8, 1.0
    for s in range(10, 25):
        a_vals[s] = b_vals[s] = 1.0

    def agg(vals):
        seeds = sorted(vals)
        return SeedAggregate(
            mode="test", seeds=seeds,
            per_seed=[{"seed": s, "m": vals[s]} for s in seeds],
        )

    cmp = compare_paired(agg(a_vals), agg(b_vals), metric="m",
                         name_a="A", name_b="B")

    assert cmp.n_pairs == 25
    assert cmp.n_wins_a == 9
    assert cmp.n_losses_a == 1, "losses must be counted directly, not derived"
    assert cmp.n_ties == 15
    assert cmp.n_wins_a + cmp.n_losses_a + cmp.n_ties == cmp.n_pairs

    # The decided-seeds test finds the effect; the tie-charging version does not.
    assert _sign_test_p(cmp.n_wins_a, cmp.n_losses_a) <= 0.05
    assert _sign_test_p(cmp.n_wins_a, cmp.n_pairs - cmp.n_wins_a) > 0.05


# ---------------------------------------------------------------------------
# 21. A diagnostic described a split the experiments never used
# ---------------------------------------------------------------------------
#
# ExperimentSpec.dev_fraction is 0.25. scripts/eval_sizes.py defaulted to 0.2,
# and so did the replication loop in scripts/per_template_errors.py.
#
# For eval_sizes that meant every subset size and binomial floor reported on
# 2026-11-02 described a split no run had ever used -- the dev sets were a
# quarter smaller than the real ones, so the floors were overstated and the
# observed/floor ratios understated (2.87 and 2.95 against the true 3.34 and
# 4.07). The conclusion survived because the error was conservative, which is
# luck rather than method.
#
# For per_template_errors it was fatal rather than cosmetic: a different
# dev_fraction is a different dev set, and the replication diverged from the
# recorded runs by up to 10 accuracy points. Only the script's own validation
# against recorded per-seed accuracy caught it.


def test_diagnostics_read_dev_fraction_from_the_experiment_spec():
    """A diagnostic's split must match the split the experiments actually use.

    Hardcoding a plausible-looking 0.2 produced a report about a split nothing
    had run. These must track ExperimentSpec, not restate it.
    """
    import importlib.util
    import pathlib

    from chartgen.router.train import ExperimentSpec

    expected = ExperimentSpec().dev_fraction
    scripts = pathlib.Path(__file__).parent.parent / "scripts"

    for name in ("eval_sizes.py", "per_template_errors.py"):
        path = scripts / name
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8")
        assert "default=0.2)" not in source, (
            f"{name} hardcodes a dev_fraction default; it must read "
            f"ExperimentSpec().dev_fraction (currently {expected})"
        )
        assert "ExperimentSpec" in source, (
            f"{name} must derive dev_fraction from ExperimentSpec"
        )

    # per_template_errors exposes it as a module constant; check the value.
    spec = importlib.util.spec_from_file_location(
        "_ptе", scripts / "per_template_errors.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.DEV_FRACTION == expected, (
        f"per_template_errors.DEV_FRACTION={module.DEV_FRACTION} but "
        f"ExperimentSpec says {expected}"
    )


def test_replication_loop_matches_run_router_experiment():
    """The per-template script re-implements training; it must match exactly.

    Any divergence makes its per-template attribution confidently wrong. Run
    both paths on the cheap hashed arm and require bit-identical per-seed
    accuracy.
    """
    import importlib.util
    import pathlib

    from chartgen.router.cache import build_bank
    from chartgen.router.datagen import generate
    from chartgen.router.features import build_extractor
    from chartgen.router.head import HeadConfig
    from chartgen.router.train import ExperimentSpec, run_router_experiment

    scripts = pathlib.Path(__file__).parent.parent / "scripts"
    spec_mod = importlib.util.spec_from_file_location(
        "_pte2", scripts / "per_template_errors.py")
    pte = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(pte)

    examples = generate(40)
    bank = build_bank(build_extractor("hashed", dim=128, n_layers=3),
                      [e.question for e in examples], None)

    for seed in range(3):
        official = run_router_experiment(examples, bank, ExperimentSpec(
            arm="hashed", layer=-1, split="template_disjoint_balanced", seed=seed,
            run_gate=False, head=HeadConfig(backend="numpy", max_epochs=60)))
        _, y_true, y_pred = pte.build_arm_predictions(
            examples, bank, -1, "template_disjoint_balanced", seed,
            pte.DEV_FRACTION, "numpy", 60)
        replicated = float((y_true == y_pred).mean())
        assert abs(official["accuracy"] - replicated) < 1e-12, (
            f"seed {seed}: run_router_experiment {official['accuracy']:.9f} vs "
            f"replication {replicated:.9f}"
        )


# ---------------------------------------------------------------------------
# 22. A script run by hand loaded a model onto another user's GPU
# ---------------------------------------------------------------------------
#
# Settings.resolve_device() returned bare "cuda" whenever torch reported a GPU.
# torch then takes cuda:0. On the shared node GPU 0 was running another user's
# 90 GiB vLLM job, so scripts/per_template_errors.py loaded Qwen2.5-1.5B there,
# took 2.82 GiB of it and died with OOM.
#
# The sweeps were never exposed because scripts/node/run_shard.sh exports
# CUDA_VISIBLE_DEVICES per tmux window. Nothing protected a script run directly,
# and "remember to pin it" is not a safeguard -- the first script run by hand
# after the launchers were written hit it immediately.
#
# Guarded centrally in resolve_device so one check covers every entry point,
# including ones not written yet. Single-GPU machines are exempt: device 0 is
# the only option there.


def _settings_with_fake_torch(monkeypatchless_env, device_count, available=True):
    """Settings.resolve_device() against a stubbed torch.cuda."""
    import sys
    import types

    from chartgen.config import Settings

    import dataclasses

    fake = types.ModuleType("torch")
    fake.cuda = types.SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: device_count,
    )
    real = sys.modules.get("torch")
    sys.modules["torch"] = fake
    try:
        # Settings is frozen, so replace rather than mutate.
        settings = dataclasses.replace(Settings.load(), device="auto")
        return settings.resolve_device()
    finally:
        if real is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = real


def test_resolve_device_refuses_implicit_gpu_choice_on_a_shared_node():
    """Multiple GPUs visible and no pinning must raise, not silently take 0."""
    import os
    import re

    saved = os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    try:
        try:
            got = _settings_with_fake_torch(None, device_count=4)
        except RuntimeError as exc:
            message = str(exc)
            assert "CUDA_VISIBLE_DEVICES" in message
            # The message must tell the reader how to fix it, not just complain.
            assert re.search(r"CUDA_VISIBLE_DEVICES=\d", message), message
        else:
            raise AssertionError(
                f"resolve_device returned {got!r} with 4 GPUs visible and no "
                f"pinning; it must refuse"
            )
    finally:
        if saved is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved


def test_resolve_device_allows_a_pinned_or_single_gpu():
    """The guard must not fire where there is nothing to get wrong."""
    import os

    saved = os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    try:
        # One GPU: device 0 is the only choice.
        assert _settings_with_fake_torch(None, device_count=1) == "cuda"
        # No GPU at all: CPU, no complaint.
        assert _settings_with_fake_torch(None, device_count=0,
                                         available=False) == "cpu"
        # Many GPUs but explicitly pinned: fine.
        os.environ["CUDA_VISIBLE_DEVICES"] = "2"
        assert _settings_with_fake_torch(None, device_count=4) == "cuda"
    finally:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if saved is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = saved


def test_gpu_flag_is_applied_before_any_torch_import():
    """--gpu has to be read from argv, not from argparse.

    CUDA_VISIBLE_DEVICES must be set before the first torch import. argparse
    runs inside main(), by which time torch has already selected a device, so a
    conventionally-parsed --gpu flag would be decorative.
    """
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).parent.parent / "scripts" / "per_template_errors.py"
    spec = importlib.util.spec_from_file_location("_pte3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._pin_gpu_from_argv(["prog", "--gpu", "2"]) == "2"
    assert module._pin_gpu_from_argv(["prog", "--gpu=3"]) == "3"
    assert module._pin_gpu_from_argv(["prog", "--seeds", "5"]) is None

    # The pinning call must sit above the chartgen imports in the source, or it
    # runs too late regardless of being correct.
    source = path.read_text(encoding="utf-8")
    pin_at = source.index("_PINNED_GPU = _pin_gpu_from_argv")
    import_at = source.index("from chartgen.router.train import ExperimentSpec")
    assert pin_at < import_at, (
        "the GPU pin must execute before the first chartgen (and therefore "
        "torch) import"
    )


def test_per_template_validates_before_building_feature_banks():
    """The cheap registry check must precede the expensive forward pass.

    Validating after building meant a full Qwen2.5-1.5B pass over every
    question, then aborting because the sweep had not been run. On a shared node
    that is minutes of someone else's GPU time spent to discover a missing file.
    """
    import pathlib

    source = (pathlib.Path(__file__).parent.parent / "scripts"
              / "per_template_errors.py").read_text(encoding="utf-8")
    validate_at = source.index("Validate BEFORE building anything")
    build_at = source.index("bank = build_bank(")
    assert validate_at < build_at, (
        "the registry validation must appear before the first build_bank call"
    )


# ---------------------------------------------------------------------------
# 23. A sweep skipped every config as "done" after the corpus changed
# ---------------------------------------------------------------------------
#
# Config.id hashes the config dict, which says nothing about the question
# corpus. So a configuration completed on corpus A looked identical to the same
# configuration on corpus B, and the resume check treated it as done.
#
# After 20 templates were added, re-running the arm sweep skipped all 24
# configs, printed "(no results)", exited 0 after eleven seconds, and left the
# previous corpus's numbers sitting in the registry looking current. The only
# visible symptom was index.csv not growing.
#
# Bumping the experiment name worked around it but depends on remembering, and
# fails silently when the config file on the machine running the sweep is older
# than the one that was edited -- which is exactly how it was hit.


def _index_row(experiment, config_id, corpus, status="ok"):
    return {"experiment": experiment, "status": status,
            "notes": f"config_id={config_id}", "corpus": corpus}


def test_resume_ignores_runs_from_a_different_corpus():
    """A config completed on another corpus must NOT count as done."""
    from chartgen.experiment.sweep import _completed_config_ids

    class FakeRegistry:
        def __init__(self, rows):
            self.rows = rows

        def list_runs(self, experiment=None):
            if experiment:
                return [r for r in self.rows if r["experiment"] == experiment]
            return self.rows

    registry = FakeRegistry([
        _index_row("e", "aaa", "corpus_old"),
        _index_row("e", "bbb", "corpus_new"),
        _index_row("e", "ccc", "corpus_old"),
    ])

    done, others = _completed_config_ids(registry, "e", "corpus_new")
    assert done == {"bbb"}, f"only the current corpus counts; got {done}"
    assert others == 2, "the caller needs the count to explain the re-run"

    # Same registry, old corpus: the other two count and the new one does not.
    done, others = _completed_config_ids(registry, "e", "corpus_old")
    assert done == {"aaa", "ccc"}
    assert others == 1


def test_resume_does_not_trust_runs_with_no_recorded_corpus():
    """Pre-fingerprint rows must be re-run, not assumed to match.

    Nothing can confirm which corpus produced them, and assuming is the failure
    this check exists to prevent. Re-running some old work is the right way for
    this to be wrong.
    """
    from chartgen.experiment.sweep import _completed_config_ids

    class FakeRegistry:
        def list_runs(self, experiment=None):
            return [_index_row("e", "legacy", ""),
                    _index_row("e", "current", "corpus_new")]

    done, others = _completed_config_ids(FakeRegistry(), "e", "corpus_new")
    assert done == {"current"}
    assert others == 1

    # With no corpus known at all, fall back to the old behaviour rather than
    # refusing to resume anything.
    done, others = _completed_config_ids(FakeRegistry(), "e", None)
    assert done == {"legacy", "current"}
    assert others == 0


def test_resume_still_ignores_failed_runs():
    """A crashed run must not block a retry, corpus check or not."""
    from chartgen.experiment.sweep import _completed_config_ids

    class FakeRegistry:
        def list_runs(self, experiment=None):
            return [_index_row("e", "bad", "corpus_new", status="failed"),
                    _index_row("e", "good", "corpus_new")]

    done, _ = _completed_config_ids(FakeRegistry(), "e", "corpus_new")
    assert done == {"good"}


def test_where_can_filter_on_corpus_to_recover_a_mixed_experiment():
    """An experiment spanning two corpora must stay readable, not just blocked.

    arm_pooling_v2 ended up with 24 records from each of two corpora after a
    sweep launched with a stale config file. Refusing to tabulate it is correct,
    but without a way to pick a corpus the established results became
    unreachable -- the guard would have destroyed access to the very numbers it
    was protecting.

    `corpus` is not a config field: a run is subject to a corpus rather than
    choosing one, so it lives in the environment snapshot and --where has to
    reach it specially.
    """
    import os
    import pathlib
    import subprocess
    import sys
    import tempfile

    from chartgen.experiment.registry import Registry, RunRecord

    root = pathlib.Path(tempfile.mkdtemp()) / "runs"
    registry = Registry(root)
    for corpus in ("corpus_one", "corpus_two"):
        for arm in ("decoder", "encoder"):
            record = RunRecord(experiment="mixed",
                               config={"arm": arm, "layer": -1})
            per_seed = [{"seed": s, "accuracy": 0.9} for s in range(5)]
            record.metrics = {"accuracy": 0.9}
            record.history = {"per_seed": per_seed}
            record.environment = {"corpus": {"corpus": corpus}}
            registry.save(record)

    repo = pathlib.Path(__file__).parent.parent
    env = dict(os.environ, PYTHONPATH=str(repo / "src"))

    def run(*extra):
        return subprocess.run(
            [sys.executable, str(repo / "scripts" / "compare.py"), "mixed",
             "--runs", str(root), "--metrics", "accuracy", *extra],
            capture_output=True, text=True, env=env, cwd=str(repo))

    # Unfiltered: refuse, and name both corpora so the reader can choose.
    bare = run()
    assert bare.returncode == 1, bare.stdout
    assert "DIFFERENT QUESTION CORPORA" in bare.stdout
    assert "--where corpus=corpus_one" in bare.stdout
    assert "--where corpus=corpus_two" in bare.stdout

    # Filtered: proceed on exactly the chosen corpus.
    picked = run("--where", "corpus=corpus_one")
    assert picked.returncode == 0, picked.stdout
    assert "kept 2 of 4" in picked.stdout

    # A corpus that matches nothing must fail loudly, not silently show all.
    missing = run("--where", "corpus=nope")
    assert missing.returncode == 1
    assert "matched none" in missing.stdout


# ---------------------------------------------------------------------------
# 24. The subordination probe's matched pairs must really be matched
# ---------------------------------------------------------------------------
#
# The probe's whole premise is that each pair has an identical word multiset, so
# a bag of words cannot separate them BY CONSTRUCTION. If a pair drifts -- one
# word changed in an edit -- the premise silently fails and the arms get
# interpreted against a baseline that does carry signal. That is the findings
# 003 mistake, and the probe is the place it would do most damage.


def test_subordination_probe_pairs_are_word_for_word_identical():
    """Every matched pair must share a literal-word and slot multiset."""
    import importlib.util
    import pathlib

    path = (pathlib.Path(__file__).parent.parent / "scripts"
            / "subordination_probe.py")
    spec = importlib.util.spec_from_file_location("_probe", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    problems = probe.word_multisets_match()
    assert not problems, f"matched pairs have drifted: {problems}"

    # Every frame must contribute exactly one numeric and one textual template.
    frames = {}
    for template in probe.PROBE_TEMPLATES:
        if template.id in probe.MATCHED:
            frames.setdefault(template.id.rsplit("_", 1)[0], []).append(
                template.label.value)
    assert frames, "no matched frames found"
    for frame, labels in frames.items():
        assert sorted(labels) == ["numeric", "textual"], (frame, labels)


def test_subordination_probe_detects_a_drifted_pair():
    """The checker must fire when a pair stops matching.

    A guard nobody has watched fail is a guard that might not work -- and this
    one protects the probe's only claim to validity.
    """
    import importlib.util
    import pathlib

    from chartgen.router.datagen import Template
    from chartgen.router.labels import RouteLabel

    path = (pathlib.Path(__file__).parent.parent / "scripts"
            / "subordination_probe.py")
    spec = importlib.util.spec_from_file_location("_probe2", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    original = probe.PROBE_TEMPLATES
    try:
        # Change one literal word in the textual half of frame A.
        probe.PROBE_TEMPLATES = original[:1] + (
            Template("sub_a_txt", RouteLabel.TEXTUAL,
                     "{risk_topic} for {company} in {year}, however {metric}",
                     "contrastive", "matched: drifted"),
        ) + original[2:]
        problems = probe.word_multisets_match()
        assert problems, "the checker missed a one-word drift"
        assert any("despite" in p or "however" in p for p in problems), problems

        # And a swapped slot set must also be caught.
        probe.PROBE_TEMPLATES = original[:1] + (
            Template("sub_a_txt", RouteLabel.TEXTUAL,
                     "{risk_topic} for {company} in {year}, despite "
                     "{narrative_metric}",
                     "contrastive", "matched: drifted slots"),
        ) + original[2:]
        problems = probe.word_multisets_match()
        assert problems, "the checker missed a changed slot set"
    finally:
        probe.PROBE_TEMPLATES = original


def test_generate_templates_override_leaves_the_main_corpus_alone():
    """A probe corpus must not change the main corpus fingerprint.

    Adding probe templates to TEMPLATES would invalidate every existing record
    for the sake of a question only the probe asks.
    """
    from chartgen.router.datagen import (TEMPLATES, corpus_fingerprint,
                                         generate, summarize)

    before = corpus_fingerprint()
    n_templates = len(TEMPLATES)

    from chartgen.router.datagen import Template
    from chartgen.router.labels import RouteLabel

    probe_set = (
        Template("x_num", RouteLabel.NUMERIC, "{company} {metric} {year}"),
        Template("x_txt", RouteLabel.TEXTUAL, "{company} {risk_topic} {year}"),
        Template("x_hyb", RouteLabel.HYBRID, "{company} {metric} {risk_topic}"),
    )
    rows = generate(12, templates=probe_set)
    assert summarize(rows)["templates_used"] == 3
    assert {r.template_id for r in rows} == {"x_num", "x_txt", "x_hyb"}

    assert corpus_fingerprint() == before, "the main fingerprint moved"
    assert len(TEMPLATES) == n_templates

    # The default path must be byte-identical to not passing the argument.
    assert ([e.question for e in generate(30)]
            == [e.question for e in generate(30, templates=None)])

    # A probe set missing a label must raise rather than produce an unbalanced
    # set the head will silently mistrain on.
    try:
        generate(6, templates=probe_set[:2])
    except ValueError as exc:
        assert "hybrid" in str(exc)
    else:
        raise AssertionError("a probe set missing a label must raise")


def test_subordination_probe_covers_the_full_two_by_two():
    """Every matched frame must land in a position x interrogative cell.

    The 2x2 is the point of frames E and F: frame C (distractor leads, no
    interrogative) gave the decoder exactly 0.0000 on both halves across two
    different wordings, and the main corpus's num_despite_risk ALSO leads with
    the distractor but scores 0.9048 -- the difference being an explicit
    interrogative. A frame that falls outside the layout is silently dropped
    from that comparison, so the cells have to be checked, not assumed.
    """
    import importlib.util
    import pathlib
    import re

    path = (pathlib.Path(__file__).parent.parent / "scripts"
            / "subordination_probe.py")
    spec = importlib.util.spec_from_file_location("_probe3", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    source = path.read_text(encoding="utf-8")
    layout_keys = set(re.findall(r'"(sub_[a-z])": \(', source))
    frames = {t.id.rsplit("_", 1)[0] for t in probe.PROBE_TEMPLATES
              if t.id in probe.MATCHED}

    missing = frames - layout_keys
    assert not missing, f"matched frames absent from the 2x2 layout: {missing}"
    stale = layout_keys - frames
    assert not stale, f"layout names frames that no longer exist: {stale}"

    # All four cells must be reachable, or the design is not a 2x2.
    cells = set(re.findall(r'\("(target leads|distractor leads)", '
                           r'"(interrogative|no interrogative)"\)', source))
    assert len(cells) == 4, f"expected all four cells, found {sorted(cells)}"

    # And an interrogative frame must actually contain an interrogative, while a
    # telegraphic one must not -- otherwise the factor is mislabelled.
    for template in probe.PROBE_TEMPLATES:
        if template.id not in probe.MATCHED:
            continue
        has_wh = "what" in template.pattern.lower()
        marked = "interrogative marks target" in template.note
        assert has_wh == marked, (
            f"{template.id}: note says interrogative={marked} but pattern "
            f"{'has' if has_wh else 'lacks'} a wh-word"
        )


# ---------------------------------------------------------------------------
# 25. The results document must take its numbers from the registry
# ---------------------------------------------------------------------------
#
# Retyping accuracies into markdown is how a results document ends up
# disagreeing with the records it describes, with no way to notice afterwards.
# scripts/make_results_doc.py authors the prose and reads every figure from
# artifacts/runs/, so this checks the reading half: the right record is
# selected, the paired arithmetic is right, and the format the project's own
# test requires is still produced.


def test_results_doc_script_reads_numbers_from_the_registry(tmp_path):
    """Generate a doc from known records and check the figures match."""
    import importlib.util
    import pathlib
    import subprocess
    import sys

    import numpy as np

    from chartgen.experiment.registry import Registry, RunRecord

    root = tmp_path / "runs"
    registry = Registry(root)

    # Two target configs plus a decoy that differs only by split, so the
    # selector has to discriminate rather than take the first decoder row.
    specs = [
        ({"arm": "decoder", "split": "template_disjoint_balanced",
          "pooling": "last", "layer": "mean", "per_class": 200}, 0.80),
        ({"arm": "encoder", "split": "template_disjoint_balanced",
          "pooling": "mean", "layer": "mean", "per_class": 200}, 0.90),
        ({"arm": "decoder", "split": "template_disjoint",
          "pooling": "last", "layer": "mean", "per_class": 200}, 0.50),
    ]
    for config, base in specs:
        per_seed = [{"seed": s, "accuracy": base, "acc_easy": base,
                     "wall_seconds": 1.0} for s in range(5)]
        record = RunRecord(experiment="probe_exp", config=config)
        record.metrics = {"accuracy": base}
        record.history = {"per_seed": per_seed}
        record.duration_s = 10.0
        registry.save(record)

    script = pathlib.Path(__file__).parent.parent / "scripts" / "make_results_doc.py"
    out = tmp_path / "out.md"
    result = subprocess.run(
        [sys.executable, str(script), "--runs", str(root),
         "--experiment", "probe_exp", "--out", str(out)],
        capture_output=True, text=True,
        env={**__import__("os").environ,
             "PYTHONPATH": str(pathlib.Path(__file__).parent.parent / "src")},
        cwd=str(pathlib.Path(__file__).parent.parent))
    assert result.returncode == 0, result.stdout + result.stderr
    text = out.read_text(encoding="utf-8")

    # The format the project's own test requires.
    for heading in ("## Findings summary", "## What was done",
                    "## How I found this", "## Full detail",
                    "## Comparison with previous best"):
        assert heading in text, f"missing {heading}"
    assert "Total run time" in text
    assert text.index("## Findings summary") < text.index("## What was done")

    # The decoy must NOT have been selected: decoder is 0.80, not 0.50.
    assert "0.5000" not in text, "the decoy config leaked into the document"

    # The paired difference must be the real one: 0.80 - 0.90 = -0.10 exactly,
    # since every seed is identical here.
    assert "-0.1000" in text, f"expected the exact paired difference\n{text}"

    # And the retractions must survive into the output, since dropping them is
    # the failure this document exists to prevent.
    assert "R1." in text and "R6." in text
    assert "falsified" in text.lower()


# ---------------------------------------------------------------------------
# 26. The batch runner must agree with the scripts and configs it drives
# ---------------------------------------------------------------------------
#
# Two ways this silently breaks. run_shard.sh takes
# <gpu> <shard> <n_shards> <config> -- a four-argument signature it did NOT have
# originally -- so a caller written against the old three-argument form passes
# the shard index where the config path belongs and the sweep runs on a file
# named "0". And a batch referencing a config that does not exist wastes
# however long the earlier sweeps took before failing.
#
# This was a live problem: the container's copies of all four node scripts were
# stale relative to the node's, including run_shard.sh's signature, and a runner
# written against the stale copy would have been wrong in exactly that way.


def test_batch_runner_matches_run_shard_signature():
    """run_batch.sh must pass four arguments, in the documented order."""
    import pathlib
    import re

    node = pathlib.Path(__file__).parent.parent / "scripts" / "node"
    batch = node / "run_batch.sh"
    shard = node / "run_shard.sh"
    if not batch.exists() or not shard.exists():
        return

    shard_src = shard.read_text(encoding="utf-8")
    # How many positional parameters run_shard.sh requires.
    positional = {m for m in re.findall(r'\$\{(\d)[:?]', shard_src)}
    assert positional == {"1", "2", "3", "4"}, (
        f"run_shard.sh takes positionals {sorted(positional)}; update the batch "
        f"runner and this test together"
    )

    batch_src = batch.read_text(encoding="utf-8")
    calls = re.findall(r'run_shard\.sh\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)', batch_src)
    assert calls, "run_batch.sh never invokes run_shard.sh with four arguments"
    for gpu, shard_idx, n_shards, config in calls:
        # Whole sweeps on one GPU: shard 0 of 1.
        assert shard_idx == "0" and n_shards == "1", (
            f"batch should run whole sweeps, got shard {shard_idx} of {n_shards}"
        )
        assert "CFG" in config or config.endswith((".yaml", '.yaml"', ".yaml'")), (
            f"the fourth argument must be the config, got {config!r}"
        )


def test_batch_runner_only_names_configs_that_exist():
    """Every config the default batch references must be present."""
    import pathlib
    import re

    repo = pathlib.Path(__file__).parent.parent
    batch = repo / "scripts" / "node" / "run_batch.sh"
    if not batch.exists():
        return

    referenced = set(re.findall(r'configs/sweeps/[A-Za-z0-9_]+\.yaml',
                                batch.read_text(encoding="utf-8")))
    assert referenced, "the batch runner names no configs"
    missing = [c for c in sorted(referenced) if not (repo / c).is_file()]
    assert not missing, f"batch references configs that do not exist: {missing}"


def test_batch_configs_have_distinct_experiment_names():
    """Two sweeps sharing an experiment name produce an untabulatable mix.

    compare.py refuses an experiment spanning two corpora or holding duplicate
    labels, so colliding names would make the batch's own output unreadable.
    """
    import pathlib
    import re

    import yaml

    repo = pathlib.Path(__file__).parent.parent
    batch = repo / "scripts" / "node" / "run_batch.sh"
    if not batch.exists():
        return

    names = []
    for rel in sorted(set(re.findall(r'configs/sweeps/[A-Za-z0-9_]+\.yaml',
                                     batch.read_text(encoding="utf-8")))):
        path = repo / rel
        if path.is_file():
            names.append(yaml.safe_load(path.read_text(encoding="utf-8"))["experiment"])
    assert len(set(names)) == len(names), f"duplicate experiment names: {names}"


def test_sweep_configs_only_use_depth_relative_layers_when_model_varies():
    """A sweep varying `model` must not use absolute layer indices.

    Models differ in depth, so layer 14 is a different fraction of the stack in
    each and the comparison stops being like-for-like. select_layers raises on
    an out-of-range index, but an IN-range index on a shallower model fails
    silently -- which is the failure this catches.
    """
    import pathlib

    import yaml

    for path in sorted((pathlib.Path(__file__).parent.parent / "configs"
                        / "sweeps").glob("*.yaml")):
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        axes = spec.get("axes") or {}
        if "model" not in axes and "arm" not in axes:
            continue
        for layer in axes.get("layer", []):
            assert str(layer) in {"-1", "mean"}, (
                f"{path.name} varies {'model' if 'model' in axes else 'arm'} "
                f"and uses absolute layer {layer!r}; only -1 and 'mean' are "
                f"comparable across different depths"
            )

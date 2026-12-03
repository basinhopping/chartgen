"""A safe query is not the same as a meaningful one.

WHAT THIS GUARDS. ``validate_sql`` answers "can this be run without harm". It
has nothing to say about whether the result means anything, and on 2026-11-29 a
demo session produced a run of answers that were safe, error-free and wrong:

  * "Show revenue for Apple, Microsoft and NVIDIA in 2025" returned 53 rows for
    a three-row question, because the generated SQL never filtered on `metric`.
    Every metric came back at once and the chart stacked dollars, share counts
    and per-share amounts into bars reading 2.6 trillion.
  * "What was Apple's headcount in 2025?" answered "14.8 billion shares",
    because headcount is not a metric this corpus holds and the query happily
    returned a share count instead.
  * "Rank all 16 companies by Free Cash Flow margin" answered "$0.00 for all
    16", from an empty result set.

Two checks follow, and the distinction between them is the point. A missing
metric filter is a mistake the model can fix, so it goes round the retry loop
with the reason attached. A metric the corpus does not contain cannot be fixed
by rewording, so it stops immediately and the answer names what IS available.

The looser-than-expected rule on the first check is deliberate and is tested
here: selecting the metric column is as good as filtering on it, because either
one makes the rows tell you which metric they are.
"""

from __future__ import annotations

import pytest

from chartgen.specialists.sql_specialist import (
    METRIC_KEYED_RELATIONS,
    metrics_referenced,
    missing_metric_filter,
    unknown_metrics,
)

ALLOWED = ("revenue", "net_income", "operating_income", "gross_profit",
           "rd_expense", "operating_cash_flow", "total_assets")

#: The query from the demo session, verbatim in shape.
THE_53_ROW_QUERY = (
    "SELECT ticker, fiscal_year, value, unit FROM v_annual_metrics "
    "WHERE ticker IN ('AAPL','MSFT','NVDA') AND fiscal_year = 2025 LIMIT 500"
)


# ---------------------------------------------------------------------------
# the metric filter
# ---------------------------------------------------------------------------
def test_the_query_that_returned_53_rows_is_rejected():
    reason = missing_metric_filter(THE_53_ROW_QUERY)
    assert reason is not None
    assert "metric" in reason


def test_a_metric_equality_predicate_is_enough():
    assert missing_metric_filter(
        "SELECT fiscal_year, value FROM v_annual_metrics "
        "WHERE ticker = 'AAPL' AND metric = 'revenue' LIMIT 500") is None


def test_a_metric_in_list_is_enough():
    assert missing_metric_filter(
        "SELECT * FROM v_annual_metrics "
        "WHERE metric IN ('revenue', 'net_income') LIMIT 500") is None


def test_selecting_the_metric_column_is_enough_without_a_filter():
    # "what metrics do you have for Apple" is a real question and must not be
    # rejected. The rows say which metric each one is, so they are readable.
    assert missing_metric_filter(
        "SELECT DISTINCT metric FROM v_annual_metrics "
        "WHERE ticker = 'AAPL' LIMIT 500") is None


def test_select_star_is_enough_because_it_brings_the_metric_column():
    assert missing_metric_filter(
        "SELECT * FROM v_annual_metrics WHERE ticker = 'AAPL' LIMIT 500") is None


def test_grouping_by_metric_is_enough():
    assert missing_metric_filter(
        "SELECT metric, count(*) FROM v_annual_metrics "
        "GROUP BY metric LIMIT 500") is None


def test_relations_that_are_not_metric_keyed_need_nothing():
    for sql in (
        "SELECT ticker, name FROM companies LIMIT 50",
        "SELECT accession, fiscal_year FROM filings LIMIT 50",
        "SELECT ticker, section FROM v_chunks LIMIT 50",
    ):
        assert missing_metric_filter(sql) is None


def test_metrics_available_column_is_not_a_metric_predicate():
    # v_coverage has a `metrics_available` count. A regex matching `metric`
    # loosely would read that as a predicate and wave the query through.
    sql = "SELECT ticker, metrics_available FROM v_coverage LIMIT 50"
    assert missing_metric_filter(sql) is None  # not metric-keyed anyway
    assert metrics_referenced(sql) == []


def test_the_relation_name_itself_is_not_a_metric_predicate():
    # `v_annual_metrics` contains the substring "metric". Word boundaries treat
    # `_` as a word character, so this must not match, or the check would
    # always pass on exactly the relation it exists to protect.
    assert missing_metric_filter(THE_53_ROW_QUERY) is not None


def test_every_named_relation_is_actually_checked():
    for relation in METRIC_KEYED_RELATIONS:
        sql = f"SELECT ticker, value FROM {relation} LIMIT 10"
        assert missing_metric_filter(sql) is not None, relation


# ---------------------------------------------------------------------------
# unknown metrics
# ---------------------------------------------------------------------------
def test_a_metric_the_corpus_lacks_is_named():
    assert unknown_metrics(
        "SELECT * FROM v_annual_metrics WHERE metric = 'free_cash_flow_margin'",
        ALLOWED) == ["free_cash_flow_margin"]


def test_headcount_is_caught_before_it_becomes_a_share_count():
    assert unknown_metrics(
        "SELECT * FROM v_annual_metrics WHERE ticker='AAPL' AND metric='headcount'",
        ALLOWED) == ["headcount"]


def test_known_metrics_pass():
    assert unknown_metrics(
        "SELECT * FROM v_annual_metrics WHERE metric = 'revenue'", ALLOWED) == []
    assert unknown_metrics(
        "SELECT * FROM v_annual_metrics WHERE metric IN ('revenue','net_income')",
        ALLOWED) == []


def test_a_mixed_list_reports_only_the_unknown_ones():
    assert unknown_metrics(
        "SELECT * FROM v_annual_metrics "
        "WHERE metric IN ('revenue', 'ebitda', 'net_income', 'headcount')",
        ALLOWED) == ["ebitda", "headcount"]


def test_matching_ignores_case():
    assert unknown_metrics(
        "SELECT * FROM v_annual_metrics WHERE metric = 'Revenue'", ALLOWED) == []


def test_an_empty_allow_list_disables_the_check():
    # static_card() can carry no metrics. Flagging every name against an empty
    # list would reject every query rather than none.
    assert unknown_metrics(
        "SELECT * FROM v_annual_metrics WHERE metric = 'revenue'", ()) == []


def test_metrics_referenced_reads_both_forms():
    assert metrics_referenced(
        "WHERE metric = 'revenue'") == ["revenue"]
    assert metrics_referenced(
        "WHERE metric IN ('revenue', 'net_income')") == ["revenue", "net_income"]
    assert metrics_referenced("WHERE ticker = 'AAPL'") == []


def test_literals_after_the_metric_predicate_are_not_metrics():
    # The bug this pins: a pattern that scanned to the end of the line read the
    # ticker as a metric name, and refused the query with "the corpus has no
    # metric named 'MSFT'". Almost every real query has predicates after the
    # metric, so this rejected nearly everything.
    sql = ("SELECT fiscal_year, value, unit FROM v_annual_metrics "
           "WHERE metric = 'total_assets' AND ticker = 'MSFT' "
           "AND fiscal_year = 2023 ORDER BY fiscal_year LIMIT 500")
    assert metrics_referenced(sql) == ["total_assets"]
    assert unknown_metrics(sql, ALLOWED + ("total_assets",)) == []


def test_literals_before_the_metric_predicate_are_not_metrics():
    sql = ("SELECT * FROM v_annual_metrics WHERE ticker = 'NVDA' "
           "AND metric = 'revenue' LIMIT 500")
    assert metrics_referenced(sql) == ["revenue"]


def test_an_in_list_does_not_swallow_the_rest_of_the_clause():
    sql = ("SELECT * FROM v_annual_metrics "
           "WHERE metric IN ('revenue', 'net_income') "
           "AND ticker IN ('AAPL', 'MSFT') LIMIT 500")
    assert metrics_referenced(sql) == ["revenue", "net_income"]
    assert unknown_metrics(sql, ALLOWED) == []


def test_the_stub_backends_own_sql_is_accepted():
    # The stub generates SQL for the offline path and for several tests. If the
    # semantics check rejects its output, every one of those breaks, which is
    # how this bug was found.
    pytest.importorskip("numpy")
    from chartgen.db.schema_card import static_card
    from chartgen.llm.backend import StubBackend

    card = static_card()
    stub = StubBackend()
    for question in (
        "What was Microsoft's total assets in 2023?",
        "What was Apple's revenue in 2024?",
        "Which company had the highest net income in 2025?",
    ):
        sql = stub.generate(card.render(), f"Question: {question}\nSQL:")
        assert missing_metric_filter(sql) is None, sql
        assert unknown_metrics(sql, card.metrics) == [], sql


# ---------------------------------------------------------------------------
# the specialist wiring
# ---------------------------------------------------------------------------
class _Card:
    """Minimal schema card: the specialist only reads `metrics` and `render`."""

    def __init__(self, metrics):
        self.metrics = tuple(metrics)

    def render(self, **kwargs):
        return "schema"


class _Backend:
    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, system, user, max_new_tokens=400):
        self.calls += 1
        return self.responses[min(self.calls - 1, len(self.responses) - 1)]


def _connect_empty():
    raise AssertionError(
        "the database must not be reached when the query is rejected first")


def test_an_unknown_metric_stops_without_a_retry_or_a_query():
    # 'widget_count' is close to nothing in the vocabulary, so there is no
    # repair to make and no point generating again.
    from chartgen.specialists.sql_specialist import SqlSpecialist

    backend = _Backend([
        "SELECT * FROM v_annual_metrics WHERE metric = 'widget_count' LIMIT 500"])
    spec = SqlSpecialist(backend=backend, card=_Card(ALLOWED),
                         connect=_connect_empty, max_attempts=2)
    result = spec.run("What was Apple's widget count in 2025?")

    assert result.ok is False
    assert result.unanswerable is True
    assert backend.calls == 1, "retrying cannot conjure a metric that is absent"
    assert "widget_count" in result.error
    assert "revenue" in result.error, "the error must say what IS available"
    assert result.attempts[-1].stage == "unknown_metric"


def test_a_metric_written_differently_is_repaired_not_refused():
    # The Netflix case: the model wrote 'stockbasedcompensation' for a metric
    # stored as 'stock_based_compensation', which holds a real value. That is
    # the same name punctuated differently, not a missing metric.
    from chartgen.specialists.sql_specialist import SqlSpecialist

    metrics = ALLOWED + ("stock_based_compensation",)
    backend = _Backend([
        "SELECT * FROM v_annual_metrics WHERE ticker = 'NFLX' "
        "AND metric = 'stockbasedcompensation' LIMIT 500"])
    spec = SqlSpecialist(backend=backend, card=_Card(metrics),
                         connect=lambda: None, max_attempts=2)
    spec._execute = lambda sql: ([{"value": 368449000.0}], None)  # type: ignore[method-assign]

    result = spec.run("How much stock based compensation did Netflix report in 2025?")
    assert result.ok is True
    assert backend.calls == 1, "a spelling repair needs no second generation"
    assert "'stock_based_compensation'" in result.sql
    assert result.repairs == {"stockbasedcompensation": "stock_based_compensation"}


def test_an_unsupported_concept_is_refused_before_generating():
    # The worst failure the battery produced: asked for Apple's EBITDA the
    # model wrote metric = 'operating_income' and the narration reported
    # $133.1 billion AS EBITDA. Every identifier was valid and every figure
    # was real; only the label was wrong, which no check on names or numbers
    # can see. So the question is refused before a query exists.
    from chartgen.specialists.sql_specialist import SqlSpecialist

    backend = _Backend(["SELECT 1"])
    spec = SqlSpecialist(backend=backend, card=_Card(ALLOWED),
                         connect=_connect_empty, max_attempts=2)
    result = spec.run("What was Apple's EBITDA in 2025?")

    assert result.ok is False
    assert result.unanswerable is True
    assert backend.calls == 0, "nothing should be generated for a concept not held"
    assert "EBITDA" in result.error
    assert result.attempts[-1].stage == "concept"


def test_the_concept_guard_leaves_real_questions_alone():
    from chartgen.specialists.sql_specialist import unsupported_concept

    for q in ("What was Cisco's cost of revenue in 2025?",
              "How much did NVIDIA spend on research and development in 2025?",
              "Show Oracle's operating income by fiscal year",
              "What was Apple's operating cash flow in 2025?",
              "Compare R&D spending across AMD, Intel and NVIDIA in 2025",
              "TXN shares outstanding",
              "How much debt is Oracle carrying"):
        assert unsupported_concept(q) is None, q


def test_a_missing_metric_filter_is_retried_with_the_reason():
    from chartgen.specialists.sql_specialist import SqlSpecialist

    fixed = ("SELECT ticker, fiscal_year, value FROM v_annual_metrics "
             "WHERE metric = 'revenue' LIMIT 500")
    backend = _Backend([THE_53_ROW_QUERY, fixed])
    rows = [{"ticker": "AAPL", "fiscal_year": 2025, "value": 1.0}]

    class _Conn:
        def close(self):
            pass

    spec = SqlSpecialist(backend=backend, card=_Card(ALLOWED),
                         connect=lambda: _Conn(), max_attempts=2)
    spec._execute = lambda sql: (rows, None)  # type: ignore[method-assign]

    result = spec.run("Show revenue for Apple, Microsoft and NVIDIA in 2025")
    # The question names exactly one metric, so the predicate is knowable and
    # is written in rather than asked for. The retry path was given this same
    # reason twice in a live session and produced the same unfiltered query
    # both times.
    assert backend.calls == 1
    assert result.ok is True
    assert "metric = 'revenue'" in result.sql
    assert result.repairs.get("<metric filter>") == "revenue"
    assert fixed  # the hand-written corrected query is no longer needed


# ---------------------------------------------------------------------------
# tickers
# ---------------------------------------------------------------------------
REAL_TICKERS = ("AAPL", "ADBE", "AMD", "AMZN", "AVGO", "CRM", "CSCO", "GOOGL",
                "INTC", "META", "MSFT", "NFLX", "NVDA", "ORCL", "QCOM", "TXN")


def test_the_adobe_bug_is_caught_and_corrected():
    # Asked about Adobe the model wrote ticker = 'ADB'. Valid SQL, zero rows,
    # and before the guard the only signal was an empty answer.
    from chartgen.specialists.sql_specialist import suggest_ticker, unknown_tickers

    sql = "SELECT * FROM v_annual_metrics WHERE ticker = 'ADB' AND metric = 'revenue'"
    assert unknown_tickers(sql, REAL_TICKERS) == ["ADB"]
    assert suggest_ticker("ADB", REAL_TICKERS) == "ADBE"


def test_a_user_typo_is_corrected_too():
    from chartgen.specialists.sql_specialist import suggest_ticker

    assert suggest_ticker("APPL", REAL_TICKERS) == "AAPL"
    assert suggest_ticker("GOOG", REAL_TICKERS) == "GOOGL"


def test_a_company_outside_the_corpus_has_no_suggestion():
    # The distinction that matters: a near miss is worth a retry, a company
    # that simply is not here is not, and the two need different answers.
    from chartgen.specialists.sql_specialist import suggest_ticker

    assert suggest_ticker("TSLA", REAL_TICKERS) is None
    assert suggest_ticker("IBM", REAL_TICKERS) is None


def test_known_tickers_are_left_alone():
    from chartgen.specialists.sql_specialist import unknown_tickers

    assert unknown_tickers(
        "WHERE ticker = 'AAPL' AND metric = 'revenue'", REAL_TICKERS) == []
    assert unknown_tickers(
        "WHERE ticker IN ('AAPL','MSFT') AND metric = 'revenue'",
        REAL_TICKERS) == []


def test_ticker_and_metric_extraction_do_not_bleed_into_each_other():
    from chartgen.specialists.sql_specialist import (
        metrics_referenced, tickers_referenced)

    sql = ("SELECT fiscal_year, value FROM v_annual_metrics "
           "WHERE metric = 'total_assets' AND ticker = 'MSFT' "
           "AND fiscal_year = 2023 LIMIT 500")
    assert metrics_referenced(sql) == ["total_assets"]
    assert tickers_referenced(sql) == ["MSFT"]


def test_a_near_miss_ticker_is_retried_with_the_correction():
    from chartgen.specialists.sql_specialist import SqlSpecialist

    class _CardWithCompanies:
        metrics = ("revenue",)
        companies = tuple((t, t) for t in REAL_TICKERS)

        def render(self, **kwargs):
            return "schema"

    bad = "SELECT * FROM v_annual_metrics WHERE ticker = 'ADB' AND metric = 'revenue' LIMIT 500"
    good = "SELECT * FROM v_annual_metrics WHERE ticker = 'ADBE' AND metric = 'revenue' LIMIT 500"
    backend = _Backend([bad, good])
    spec = SqlSpecialist(backend=backend, card=_CardWithCompanies(),
                         connect=lambda: None, max_attempts=2)
    spec._execute = lambda sql: ([{"ticker": "ADBE", "value": 1.0}], None)  # type: ignore[method-assign]

    result = spec.run("How about adobes revenue over the last few years")
    # Repaired in place rather than retried. The retry path existed, was given
    # the correction, and the model wrote 'ADB' a second time anyway, so the
    # known-correct value is substituted instead of asked for again.
    assert backend.calls == 1
    assert result.ok is True
    assert "'ADBE'" in result.sql
    assert result.repairs["ADB"] == "ADBE"
    # "over the last few years" also asks for a series, so the year column is
    # added to the projection in the same pass.
    assert result.repairs.get("<time column>") == "fiscal_year"
    assert good  # the hand-written "fixed" query is no longer needed


def test_a_company_not_in_the_corpus_stops_without_a_retry():
    from chartgen.specialists.sql_specialist import SqlSpecialist

    class _CardWithCompanies:
        metrics = ("revenue",)
        companies = tuple((t, t) for t in REAL_TICKERS)

        def render(self, **kwargs):
            return "schema"

    backend = _Backend([
        "SELECT * FROM v_annual_metrics WHERE ticker = 'TSLA' AND metric = 'revenue' LIMIT 500"])
    spec = SqlSpecialist(backend=backend, card=_CardWithCompanies(),
                         connect=_connect_empty, max_attempts=2)
    result = spec.run("What was Tesla's revenue in 2024?")

    assert result.ok is False
    assert result.unanswerable is True
    assert backend.calls == 1
    assert "TSLA" in result.error
    assert "AAPL" in result.error, "the error must list what the corpus does hold"


# ---------------------------------------------------------------------------
# periods
# ---------------------------------------------------------------------------
def test_a_quarterly_question_is_refused_before_any_sql():
    # The failure this prevents: asked "what was the best quarter of Cisco in
    # 2023" the system answered "Q4, with revenue of $57.0 billion". The
    # figure was Cisco's real ANNUAL revenue and the grounding check passed it,
    # because what was invented was the period, not the number.
    from chartgen.specialists.sql_specialist import SqlSpecialist, subannual_period

    assert subannual_period("What was the best quarter of Cisco in 2023") == "quarter"

    backend = _Backend(["SELECT 1"])
    spec = SqlSpecialist(backend=backend, card=_Card(ALLOWED),
                         connect=_connect_empty, max_attempts=2)
    result = spec.run("What was the best quarter of Cisco in 2023")

    assert result.ok is False
    assert result.unanswerable is True
    assert backend.calls == 0, "no token should be generated for an impossible period"
    assert "annual" in result.error
    assert "10-Q" in result.error
    assert result.attempts[-1].stage == "period"


def test_every_subannual_wording_fires():
    from chartgen.specialists.sql_specialist import subannual_period

    for q in ("revenue over the last 12 quarters", "Show Q4 revenue for Apple",
              "monthly revenue for NVDA", "the first half-year",
              "What did Apple earn in December 2025", "weekly figures"):
        assert subannual_period(q), q


def test_annual_questions_are_untouched():
    from chartgen.specialists.sql_specialist import subannual_period

    for q in ("What was Apple's total revenue in 2026?",
              "How did Adobe's revenue change over the last few years",
              "Compare revenue for Microsoft and Oracle in 2025",
              "Show Oracle's revenue for each fiscal year",
              "What are AMD's annual operating expenses"):
        assert subannual_period(q) is None, q



# ---------------------------------------------------------------------------
# deterministic SQL repairs
# ---------------------------------------------------------------------------
def test_a_series_question_gets_its_year_column_back():
    # The live failure: asked to compare net income for two companies OVER
    # TIME, the model wrote a query with no year in it. Nine rows came back,
    # the chart had only ticker for its x axis, and nine values collapsed onto
    # two bars that read as totals.
    from chartgen.specialists.sql_specialist import (
        inject_time_column, wants_a_series)

    question = "Compare net income for Meta and Alphabet over time"
    sql = ("SELECT ticker, metric, value, unit FROM v_annual_metrics "
           "WHERE ticker IN ('META','GOOGL') AND metric IN ('net_income') "
           "ORDER BY ticker, metric LIMIT 500")
    assert wants_a_series(question)
    fixed = inject_time_column(sql)
    assert fixed is not None
    assert "fiscal_year" in fixed.split(" FROM")[0]
    # adding a column cannot change which rows come back
    assert fixed.split(" FROM", 1)[1] == sql.split(" FROM", 1)[1]


def test_aggregation_blocks_the_time_repair():
    # Adding a bare column to a grouped query changes the grouping, so it
    # stands down and the retry path handles it instead.
    from chartgen.specialists.sql_specialist import inject_time_column

    assert inject_time_column(
        "SELECT ticker, SUM(value) FROM v_annual_metrics "
        "WHERE metric='revenue' GROUP BY ticker") is None


def test_a_cte_blocks_the_metric_repair():
    # Several WHERE clauses, no way to tell from a regex which governs the
    # output. Putting the predicate in the wrong one changes the answer.
    from chartgen.specialists.sql_specialist import inject_metric_predicate

    assert inject_metric_predicate(
        "WITH x AS (SELECT * FROM v_annual_metrics WHERE ticker='AAPL') "
        "SELECT * FROM x", "revenue") is None


def test_a_question_naming_two_metrics_is_not_repaired():
    # Guessing which one was meant is the invention this file exists to stop.
    from chartgen.specialists.sql_specialist import metric_in_question

    assert metric_in_question("Compare revenue and net income", ALLOWED) is None
    assert metric_in_question("Tell me about Apple", ALLOWED) is None


def test_longest_metric_name_wins():
    from chartgen.specialists.sql_specialist import metric_in_question

    metrics = ALLOWED + ("cost_of_revenue",)
    assert metric_in_question(
        "What was Cisco's cost of revenue in 2025?", metrics) == "cost_of_revenue"


def test_series_wording_does_not_fire_on_a_single_year():
    from chartgen.specialists.sql_specialist import wants_a_series

    assert not wants_a_series("What was Apple's revenue in 2026?")
    assert not wants_a_series("Which company had the highest net income in 2025?")
    assert wants_a_series("Show Apple's revenue for every year you have")
    assert wants_a_series("Compare net income for Meta and Alphabet over time")

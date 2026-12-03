"""Hybrid questions ask for an explanation, and the SQL model tries to write one.

WHAT THIS GUARDS. A hybrid question carries two halves: figures and prose. Only
the figures half is SQL's job, but the whole question reaches the SQL prompt,
and in one battery of six hybrid questions three of them produced a query that
tried to answer the prose half in SQL.

    description AS filing_comment              -- column does not exist
    CASE WHEN metric = 'research_and_development'
         THEN 'R&D Spending' ... END            -- column does not exist
    CONCAT('Net Income:', CAST(value AS TEXT)) AS description

The first two failed loudly, which is survivable. The third RAN. It returned
five real Intel rows with ``fiscal_year`` dropped on the way through a CTE and
a built string in its place, so the chart drew bars labelled
"Net Income:19868000000" and the narration invented the years.

So building text is refused before execution, the schema card says the prose
half is answered elsewhere, and the chart will not put a free-text column on
an axis even if one reaches it.
"""

from __future__ import annotations

from chartgen.orchestrate.chartspec import (
    _looks_like_prose,
    choose_encodings,
    profile_columns,
)
from chartgen.specialists.sql_specialist import (
    inject_time_column,
    invented_text_column,
    years_outside_coverage,
)

INTEL_SQL = """
WITH intel_net_income_growth AS (
  SELECT ticker, metric, value, unit,
    CASE WHEN metric = 'net_income' THEN 'Intel Corporation'
         ELSE 'Unknown' END AS company_name
  FROM v_annual_metrics WHERE ticker = 'INTC' AND metric IN ('net_income')
)
SELECT ticker, metric, value, unit, company_name,
  CASE WHEN metric = 'net_income'
       THEN CONCAT('Net Income:', CAST(value AS TEXT))
       ELSE 'Not Net Income' END AS description
FROM intel_net_income_growth ORDER BY ticker, metric LIMIT 500
"""


def test_the_intel_query_is_refused():
    reason = invented_text_column(INTEL_SQL)
    assert reason is not None
    assert "CASE arm returning text" in reason
    assert "filing text" in reason


def test_concat_and_pipes_are_caught_too():
    assert invented_text_column(
        "SELECT CONCAT(ticker, ': ', metric) AS label, value "
        "FROM v_annual_metrics LIMIT 500")
    assert invented_text_column(
        "SELECT ticker || ' total' AS label, value "
        "FROM v_annual_metrics LIMIT 500")


def test_ordinary_queries_are_untouched():
    assert invented_text_column(
        "SELECT ticker, fiscal_year, value, unit FROM v_annual_metrics "
        "WHERE ticker = 'AAPL' AND metric = 'revenue' LIMIT 500") is None
    # A string literal in a filter is how every query names a company.
    assert invented_text_column(
        "SELECT fiscal_year, value FROM v_annual_metrics "
        "WHERE ticker IN ('META', 'GOOGL') AND metric = 'net_income' "
        "ORDER BY fiscal_year LIMIT 500") is None
    # A CASE returning a number, not text, is arithmetic and allowed.
    assert invented_text_column(
        "SELECT fiscal_year, CASE WHEN value < 0 THEN 0 ELSE value END AS v "
        "FROM v_annual_metrics LIMIT 500") is None


def test_the_time_repair_stands_down_on_a_cte():
    # It patches the first SELECT it finds, which inside a CTE is the inner
    # one, so the year would land where the outer query cannot see it and the
    # repair would report success having fixed nothing.
    assert inject_time_column(INTEL_SQL) is None


# ----------------------------------------------------------------- the chart

INTEL_ROWS = [
    {"ticker": "INTC", "metric": "net_income", "value": v,
     "company_name": "Intel Corporation",
     "description": f"Net Income:{int(v)}"}
    for v in (19_868_000_000.0, 8_014_000_000.0, 1_689_000_000.0,
              -267_000_000.0, -18_756_000_000.0)
]


def test_a_built_label_never_becomes_the_x_axis():
    columns = profile_columns(INTEL_ROWS)
    picked = choose_encodings(columns, len(INTEL_ROWS))
    assert picked["x"] is None or picked["x"].name != "description"


def test_real_labels_still_work_as_an_axis():
    rows = [
        {"ticker": "AAPL", "value": 1.0},
        {"ticker": "MSFT", "value": 2.0},
        {"ticker": "NVDA", "value": 3.0},
    ]
    picked = choose_encodings(profile_columns(rows), len(rows))
    assert picked["x"].name == "ticker"


def test_a_long_company_name_is_still_a_label():
    rows = [
        {"company": "Advanced Micro Devices, Inc.", "value": 1.0},
        {"company": "Taiwan Semiconductor Manufacturing", "value": 2.0},
        {"company": "International Business Machines", "value": 3.0},
    ]
    picked = choose_encodings(profile_columns(rows), len(rows))
    assert picked["x"].name == "company"


def test_prose_detection_needs_both_length_and_uniqueness():
    columns = {c.name: c for c in profile_columns(INTEL_ROWS)}
    assert _looks_like_prose(columns["description"], 5)
    # One value repeated across rows is a category, however long it reads.
    assert not _looks_like_prose(columns["company_name"], 5)
    assert not _looks_like_prose(columns["metric"], 5)


# -------------------------------------------------------------- year coverage

def test_a_year_before_the_corpus_is_named_as_such():
    assert years_outside_coverage(
        "SELECT value FROM v_annual_metrics WHERE fiscal_year = 2015 LIMIT 500",
        (2020, 2026)) == [2015]


def test_a_year_after_it_too():
    assert years_outside_coverage(
        "SELECT value FROM v_annual_metrics WHERE fiscal_year = 2030 LIMIT 500",
        (2020, 2026)) == [2030]


def test_ranges_and_lists_are_read():
    assert years_outside_coverage(
        "SELECT value FROM v_annual_metrics "
        "WHERE fiscal_year BETWEEN 2015 AND 2025 LIMIT 500",
        (2020, 2026)) == [2015]
    assert years_outside_coverage(
        "SELECT value FROM v_annual_metrics "
        "WHERE fiscal_year IN (2019, 2024, 2031) LIMIT 500",
        (2020, 2026)) == [2019, 2031]


def test_years_inside_the_corpus_pass():
    assert years_outside_coverage(
        "SELECT value FROM v_annual_metrics "
        "WHERE fiscal_year BETWEEN 2023 AND 2025 LIMIT 500", (2020, 2026)) == []
    # No coverage known means no claim to make about it.
    assert years_outside_coverage(
        "SELECT value FROM v_annual_metrics WHERE fiscal_year = 1999", None) == []


# ------------------------------------------------------- metric from question

def test_the_question_supplies_a_metric_the_query_invented():
    # "Show Meta's revenue trend and what management attributes it to" came
    # back filtering on metric = 'other'. That is not a near miss for anything
    # in the corpus, so it was refused as unanswerable. The question says
    # revenue, and the corpus has revenue: refusing it was the system being
    # wrong about itself.
    from chartgen.specialists.sql_specialist import metric_in_question

    metrics = ("revenue", "net_income", "gross_profit",
               "research_and_development", "capital_expenditure",
               "cost_of_revenue", "earnings_per_share")
    assert metric_in_question(
        "Show Meta's revenue trend and what management attributes it to",
        metrics) == "revenue"


def test_the_abbreviations_people_actually_type():
    from chartgen.specialists.sql_specialist import metric_in_question

    metrics = ("revenue", "net_income", "research_and_development",
               "capital_expenditure", "cost_of_revenue", "earnings_per_share")
    assert metric_in_question(
        "Compare NVIDIA's R&D spending across the years", metrics
    ) == "research_and_development"
    assert metric_in_question("How much capex did Intel do in 2025", metrics) \
        == "capital_expenditure"
    assert metric_in_question("Apple EPS 2026", metrics) == "earnings_per_share"
    assert metric_in_question("Show me AMD COGS", metrics) == "cost_of_revenue"


def test_an_alias_does_not_steal_a_question_naming_two_metrics():
    from chartgen.specialists.sql_specialist import metric_in_question

    metrics = ("revenue", "net_income", "research_and_development")
    assert metric_in_question(
        "Compare R&D and revenue for AMD", metrics) is None


# ------------------------------------------------- the prose half of a question

HYBRIDS = [
    ("How does AAPL's revenue trend from 2023 to 2026 line up with what "
     "management says drove it?", "How does AAPL's revenue trend from 2023 to 2026"),
    ("Show Microsoft's operating income over time and explain what the filing "
     "says about it", "Show Microsoft's operating income over time"),
    ("How has Intel's net income moved, and what does the company say about why?",
     "How has Intel's net income moved"),
    ("Compare NVIDIA's R&D spending across the years and what they say it is for",
     "Compare NVIDIA's R&D spending across the years"),
    ("Show Meta's revenue trend and what management attributes it to",
     "Show Meta's revenue trend"),
    ("What happened to Netflix's revenue over these years and how does the "
     "filing explain it?", "What happened to Netflix's revenue over these years"),
    ("How has Salesforce's revenue grown, and what do they credit it to?",
     "How has Salesforce's revenue grown"),
]

#: Questions with a conjunction and no prose half. Every one of these must
#: survive whole, because cutting one silently drops half the answer.
WHOLE = [
    "Compare revenue and net income for Apple",
    "Show revenue for Apple, Microsoft and NVIDIA from 2023 to 2025",
    "What was Cisco's cost of revenue in 2025?",
    "Which company has the most cash on hand?",
    "How much capex did AMD spend in 2025 versus 2023?",
    "Compare EPS for Apple and Microsoft over time",
    "Show net income for every company in 2025",
    "Compare total assets for Apple and Microsoft in 2025",
]


def test_every_hybrid_loses_only_its_prose_half():
    from chartgen.specialists.sql_specialist import numeric_half

    for question, expected in HYBRIDS:
        assert numeric_half(question) == expected, question


def test_a_plain_conjunction_is_not_a_prose_half():
    from chartgen.specialists.sql_specialist import numeric_half

    for question in WHOLE:
        assert numeric_half(question) == question, question


def test_a_cut_that_would_leave_nothing_is_not_made():
    from chartgen.specialists.sql_specialist import numeric_half

    assert numeric_half("What does Apple say about risk?") == \
        "What does Apple say about risk?"
    assert numeric_half("") == ""


# ------------------------------------------------------------- the floor

METRICS = ("revenue", "net_income", "operating_income",
           "research_and_development", "cash_and_equivalents")
COMPANIES = (("AAPL", "Apple Inc."), ("MSFT", "Microsoft Corporation"),
             ("INTC", "Intel Corporation"), ("NVDA", "NVIDIA Corporation"))


def test_the_fallback_writes_the_query_the_model_was_reaching_for():
    from chartgen.specialists.sql_specialist import fallback_query

    assert fallback_query(
        "Show Microsoft's operating income over time and explain what the "
        "filing says about it", METRICS, COMPANIES) == (
        "SELECT ticker, fiscal_year, metric, value, unit FROM v_annual_metrics "
        "WHERE ticker = 'MSFT' AND metric = 'operating_income' "
        "ORDER BY ticker, metric, fiscal_year LIMIT 500"
    )


def test_the_fallback_handles_two_metrics():
    # "Compare revenue and net income for Apple" produced ten rows with no
    # year on them, which stacked into two bars reaching 2.0T. The query it
    # needed asks for both metrics and keeps the year.
    from chartgen.specialists.sql_specialist import fallback_query

    sql = fallback_query("Compare revenue and net income for Apple",
                         METRICS, COMPANIES)
    assert "metric IN ('net_income', 'revenue')" in sql
    assert "ticker = 'AAPL'" in sql
    assert "fiscal_year" in sql.split("FROM")[0]


def test_the_fallback_handles_several_companies():
    from chartgen.specialists.sql_specialist import fallback_query

    sql = fallback_query("Compare revenue for Apple and Microsoft over time",
                         METRICS, COMPANIES)
    assert "ticker IN ('AAPL', 'MSFT')" in sql
    assert "metric = 'revenue'" in sql


def test_the_fallback_stays_out_of_questions_it_cannot_answer():
    from chartgen.specialists.sql_specialist import fallback_query

    # No company named: a ranking across all of them is not this query.
    assert fallback_query("Which company has the most cash on hand?",
                          METRICS, COMPANIES) is None
    # No metric at all.
    assert fallback_query("Tell me about Apple", METRICS, COMPANIES) is None


# ------------------------------------------------- ranking with no year named

def test_a_cross_company_superlative_needs_a_year():
    from chartgen.specialists.sql_specialist import ranking_without_a_year

    reason = ranking_without_a_year(
        "Which company has the most cash on hand?",
        "SELECT ticker, fiscal_year, value FROM v_annual_metrics "
        "WHERE metric = 'cash_and_equivalents' ORDER BY value DESC LIMIT 500")
    assert reason is not None
    assert "fiscal_year filter" in reason


def test_a_superlative_that_names_a_year_is_fine():
    from chartgen.specialists.sql_specialist import ranking_without_a_year

    assert ranking_without_a_year(
        "Which company spent the most on R&D in 2025?",
        "SELECT ticker, value FROM v_annual_metrics "
        "WHERE metric = 'research_and_development' AND fiscal_year = 2025 "
        "LIMIT 500") is None


def test_a_single_company_series_is_not_a_ranking():
    from chartgen.specialists.sql_specialist import ranking_without_a_year

    assert ranking_without_a_year(
        "Show Apple's revenue for every year you have",
        "SELECT ticker, fiscal_year, value FROM v_annual_metrics "
        "WHERE ticker = 'AAPL' AND metric = 'revenue' LIMIT 500") is None


# ------------------------------------------------ results that cannot be read

INTEL_NO_YEAR = [
    {"ticker": "INTC", "metric": "net_income", "value": v, "unit": "USD",
     "change_percentage": -200.0 + i}
    for i, v in enumerate([19.9e9, 8.0e9, 1.7e9, -0.27e9, -18.8e9])
]

APPLE_NO_YEAR = [
    {"ticker": "AAPL", "metric": m, "value": float(i), "unit": "USD"}
    for m in ("revenue", "net_income") for i in range(5)
]

RANKING_ONE_YEAR = [
    {"ticker": t, "company": f"{t} Inc", "value": 1.0, "unit": "USD"}
    for t in ("AAPL", "MSFT", "NVDA", "GOOGL")
]


def test_the_intel_shape_is_refused():
    from chartgen.specialists.sql_specialist import result_lacks_time

    reason = result_lacks_time(INTEL_NO_YEAR)
    assert reason is not None
    assert "5 rows with the same" in reason
    assert "ticker" in reason and "metric" in reason


def test_the_two_metric_apple_shape_is_refused():
    from chartgen.specialists.sql_specialist import result_lacks_time

    assert result_lacks_time(APPLE_NO_YEAR) is not None


def test_a_ranking_for_one_year_is_fine_without_a_year_column():
    # One row per company. The year lives in the WHERE clause and the result
    # is perfectly readable without it, so this must not be refused.
    from chartgen.specialists.sql_specialist import result_lacks_time

    assert result_lacks_time(RANKING_ONE_YEAR) is None


def test_a_result_with_a_year_is_never_refused():
    from chartgen.specialists.sql_specialist import result_lacks_time

    rows = [{"ticker": "AAPL", "fiscal_year": y, "value": 1.0}
            for y in (2023, 2024, 2025)]
    assert result_lacks_time(rows) is None
    assert result_lacks_time(rows[:1]) is None
    assert result_lacks_time([]) is None


def test_the_chart_will_not_stack_rows_it_cannot_separate():
    # Vega-Lite stacks a bar chart whose x values repeat, so ten Apple rows
    # became two bars reaching 2.0T. Points do not stack.
    from chartgen.orchestrate.chartspec import build_chart_spec

    spec = build_chart_spec(APPLE_NO_YEAR, question="Compare revenue and net income")
    assert spec.mark != "bar"
    assert any("share" in w and "neither summed nor" in w
               for w in spec.warnings), spec.warnings


def test_an_ordinary_chart_keeps_its_bars():
    from chartgen.orchestrate.chartspec import build_chart_spec

    rows = [{"ticker": t, "value": v}
            for t, v in (("AAPL", 3.0), ("MSFT", 2.0), ("NVDA", 1.0))]
    spec = build_chart_spec(rows, question="Which company earned most in 2025?")
    assert spec.mark == "bar"
    assert not any("share" in w for w in spec.warnings)


def test_a_multi_series_line_is_not_treated_as_an_overlap():
    # Three companies across three years repeat every x value, but the colour
    # channel separates them, so there is nothing ambiguous about it.
    from chartgen.orchestrate.chartspec import build_chart_spec

    rows = [{"ticker": t, "fiscal_year": y, "value": float(y)}
            for t in ("AAPL", "MSFT", "NVDA") for y in (2023, 2024, 2025)]
    spec = build_chart_spec(rows, question="Compare revenue over time")
    assert spec.color == "ticker"
    assert not any("share" in w for w in spec.warnings)


def test_the_year_without_the_metric_is_ambiguous_too():
    # The second disguise. "Compare revenue and net income for Apple" came
    # back with fiscal_year present and `metric` left out of the SELECT, so
    # two rows shared every year and the chart drew one line zigzagging
    # between revenue and net income. The narration then read Apple's revenue
    # as "rising from $99.8 billion in 2022", which is a net income figure.
    from chartgen.specialists.sql_specialist import result_lacks_time

    rows = [{"ticker": "AAPL", "fiscal_year": y, "value": float(y), "unit": "USD"}
            for y in (2022, 2023, 2024, 2025, 2026) for _ in range(2)]
    reason = result_lacks_time(rows)
    assert reason is not None
    assert "fiscal_year" in reason
    assert "Add metric to the SELECT." in reason


def test_the_repaired_apple_shape_passes():
    from chartgen.specialists.sql_specialist import result_lacks_time

    rows = [{"ticker": "AAPL", "fiscal_year": y, "metric": m, "value": 1.0,
             "unit": "USD"}
            for m in ("revenue", "net_income") for y in (2022, 2023)]
    assert result_lacks_time(rows) is None


def test_the_repaired_apple_shape_draws_two_series():
    from chartgen.orchestrate.chartspec import build_chart_spec

    rows = [{"ticker": "AAPL", "fiscal_year": y, "metric": m,
             "value": 1.0 if m == "revenue" else 0.5, "unit": "USD"}
            for m in ("revenue", "net_income")
            for y in (2022, 2023, 2024, 2025, 2026)]
    spec = build_chart_spec(rows, question="Compare revenue and net income")
    assert spec.x == "fiscal_year"
    assert spec.color == "metric"
    assert spec.mark == "line"
    assert not any("share" in w for w in spec.warnings), spec.warnings


def test_a_line_with_nothing_to_separate_it_becomes_points():
    from chartgen.orchestrate.chartspec import build_chart_spec

    rows = [{"ticker": "AAPL", "fiscal_year": y, "value": float(i), "unit": "USD"}
            for y in (2022, 2023, 2024) for i in range(2)]
    spec = build_chart_spec(rows, question="Compare revenue and net income")
    assert spec.mark == "point"


# ---------------------------------------------- the splitter on real traffic
#
# Every distinct question asked against the running demo across eleven logged
# batteries, filtered to the ones carrying a word the splitter looks for.
# 114 questions were replayed; exactly nine were cut and all nine were hybrid.
# The list below is the half that matters: questions with a conjunction, a
# "what", a "how" or a "say" in them that must survive whole, because a wrong
# cut here silently drops half of what was asked and nothing downstream
# notices.

ASKED_AND_KEPT = [
    "Compare Apple's gross margin percentage to Microsoft's",
    "Compare EPS for Apple and Microsoft over time",
    "Compare R&D spending across AMD, Intel and NVIDIA in 2025",
    "Compare cost of revenue for Cisco and Oracle in 2025",
    "Compare gross profit for AMD and NVIDIA across every year",
    "Compare net income for Meta and Alphabet over time",
    "Compare operating cash flow across Apple, Microsoft and Alphabet in 2025",
    "Compare revenue and net income for Apple",
    "Compare total assets for Apple, Microsoft and Alphabet in 2025",
    "How about adobes revenue over the last few years",
    "How did APPL revenue change from 2022 to 2025",
    "How has Apple's revenue done in the past few years",
    "How many employees does Intel have?",
    "How much capex did Intel do in 2025",
    "How much cash and equivalents did Apple hold in 2026?",
    "How much debt is Oracle carrying",
    "How much did Alphabet spend on advertising in 2025?",
    "How much did NVIDIA spend on research and development in 2025?",
    "How much server deprecation did AMD report for the last 3 yrs",
    "How much stock based compensation did Netflix report in 2025?",
    "Show me how Qualcomm's net income moved over the years you have",
    "Show revenue for Apple, Microsoft and NVIDIA from 2023 to 2025",
    "What does Apple say about App Store regulation?",
    "What does Meta say about regulatory risk?",
    "What risks does Netflix describe about competition?",
    "What was Apple's EPS in each year?",
    "Which company had the highest operating cash flow in 2025?",
    "Which company spent the most on R&D in 2025?",
]

ASKED_AND_CUT = [
    ("How does NVIDIA's revenue trend compare with what management says "
     "about demand?", "How does NVIDIA's revenue trend compare"),
    ("How has Intel's net income moved, and what does the company say about why",
     "How has Intel's net income moved"),
]


def test_real_traffic_survives_the_splitter():
    from chartgen.specialists.sql_specialist import numeric_half

    for question in ASKED_AND_KEPT:
        assert numeric_half(question) == question, question


def test_real_hybrids_are_cut_without_a_dangling_connector():
    from chartgen.specialists.sql_specialist import numeric_half

    for question, expected in ASKED_AND_CUT:
        got = numeric_half(question)
        assert got == expected, got
        # "compare with" is a sentence waiting for its other half.
        assert got.split()[-1].lower() not in {"with", "to", "and", "for"}

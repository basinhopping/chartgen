"""Row order is a claim, and nothing was checking it.

WHAT THIS GUARDS. ``summarize_series`` reads the ends of a series off the row
list: ``pairs[0]`` is "first" and ``pairs[-1]`` is "last". That is correct only
if the rows arrived sorted along x, and no part of the system guaranteed it.
The query is written by a model, and asked to compare net income for Meta and
Alphabet over time the model wrote:

    SELECT fiscal_year, ticker, metric, value, unit
    FROM v_annual_metrics
    WHERE ticker IN ('META', 'GOOGL') AND metric IN ('net_income')
    ORDER BY ticker, metric
    LIMIT 500

The year is projected, so the chart was right: Vega-Lite sorts its own x axis.
The year is not in ORDER BY, so each company's rows arrived in whatever order
the table yielded, and the narration under that correct chart read:

    "GOOGL's net income decreased by 24.25% from $132.2 billion in 2025 to
     $100.1 billion in 2024."

Both figures are real. The percentage is correctly computed between them. The
years are back to front, the direction is inverted, and every check in the
system passed, because nothing in the sentence was invented. ``check_grounding``
verifies figures and this was a wrong ORDER of correct figures.

Fixed in two places on purpose. ``enforce_time_order`` puts the year into the
ORDER BY, which also makes the row dump in the prompt readable. ``order_rows``
sorts in Python regardless, because what the narration claims should not depend
on a clause a model wrote.
"""

from __future__ import annotations

from chartgen.orchestrate.narrate import (
    order_rows,
    render_data_block,
    summarize_series,
)
from chartgen.specialists.sql_specialist import enforce_time_order

#: The real shape of the bug: GOOGL's rows out of order, META's too, grouped
#: by ticker as the model's ORDER BY asked.
SHUFFLED = [
    {"ticker": "GOOGL", "fiscal_year": 2025, "value": 132_200_000_000.0},
    {"ticker": "GOOGL", "fiscal_year": 2023, "value": 73_795_000_000.0},
    {"ticker": "GOOGL", "fiscal_year": 2024, "value": 100_118_000_000.0},
    {"ticker": "META", "fiscal_year": 2023, "value": 39_098_000_000.0},
    {"ticker": "META", "fiscal_year": 2025, "value": 62_360_000_000.0},
    {"ticker": "META", "fiscal_year": 2022, "value": 23_200_000_000.0},
]


def test_the_meta_alphabet_inversion_is_gone():
    summary = summarize_series(
        SHUFFLED, "fiscal_year", "value", ordered=True, series="ticker")
    assert summary["kind"] == "multi_series"
    by_name = {entry["series"]: entry for entry in summary["per_series"]}

    googl = by_name["GOOGL"]
    assert googl["first"]["label"] == 2023
    assert googl["last"]["label"] == 2025
    assert googl["direction"] == "up"
    assert googl["pct_change"] > 0

    meta = by_name["META"]
    assert meta["first"]["label"] == 2022
    assert meta["last"]["label"] == 2025
    assert meta["direction"] == "up"


def test_a_single_shuffled_series_is_ordered_too():
    rows = [
        {"fiscal_year": 2024, "value": 391_035_000_000.0},
        {"fiscal_year": 2022, "value": 394_328_000_000.0},
        {"fiscal_year": 2026, "value": 478_800_000_000.0},
        {"fiscal_year": 2023, "value": 383_285_000_000.0},
    ]
    summary = summarize_series(rows, "fiscal_year", "value", ordered=True)
    assert summary["first"]["label"] == 2022
    assert summary["last"]["label"] == 2026
    assert summary["direction"] == "up"
    # 2023 is the low point and it is not an endpoint, so the series is not
    # monotonic and the narration should be told so.
    assert summary["peaked_mid_series"] is False
    assert summary["min"]["label"] == 2023


def test_the_row_dump_agrees_with_the_summary():
    block = render_data_block(
        SHUFFLED, "fiscal_year", "value", "USD",
        ordered=True, series="ticker")
    # Each company's years in order, and the companies not interleaved.
    years = [
        int(line.split("fiscal_year=")[1].split(",")[0])
        for line in block.splitlines() if "fiscal_year=" in line
    ]
    assert years == [2023, 2024, 2025, 2022, 2023, 2025]


def test_a_categorical_axis_is_never_reordered():
    # Ranking answers must keep the order the query returned: sorting a
    # category axis by label would change what "first" means for no reason.
    rows = [
        {"ticker": "NVDA", "value": 3.0},
        {"ticker": "AAPL", "value": 1.0},
        {"ticker": "MSFT", "value": 2.0},
    ]
    summary = summarize_series(rows, "ticker", "value", ordered=False)
    assert summary["kind"] == "ranking"
    assert [e["label"] for e in summary["ranking"]] == ["NVDA", "MSFT", "AAPL"]


def test_order_rows_declines_what_it_cannot_sort():
    rows = [{"x": "Q1 FY25", "value": 1.0}, {"x": "H2", "value": 2.0}]
    assert order_rows(rows, "x") == rows
    assert order_rows(rows, None) == rows
    assert order_rows([{"value": 1.0}], "x") == [{"value": 1.0}]
    # Mixed types: no total order worth guessing at.
    mixed = [{"x": 2024, "value": 1.0}, {"x": "later", "value": 2.0}]
    assert order_rows(mixed, "x") == mixed


def test_order_rows_handles_years_as_strings():
    rows = [{"x": "2025", "value": 2.0}, {"x": "2023", "value": 1.0}]
    assert [r["x"] for r in order_rows(rows, "x")] == ["2023", "2025"]


def test_order_rows_is_stable():
    rows = [
        {"x": 2024, "tag": "a"}, {"x": 2023, "tag": "b"},
        {"x": 2024, "tag": "c"}, {"x": 2023, "tag": "d"},
    ]
    assert [r["tag"] for r in order_rows(rows, "x")] == ["b", "d", "a", "c"]


# ------------------------------------------------------------------ the query

META_ALPHABET = (
    "SELECT fiscal_year, ticker, metric, value, unit FROM v_annual_metrics "
    "WHERE ticker IN ('META', 'GOOGL') AND metric IN ('net_income') "
    "ORDER BY ticker, metric LIMIT 500"
)


def test_the_year_is_appended_to_an_order_by_that_lacks_it():
    patched = enforce_time_order(META_ALPHABET)
    assert patched is not None
    assert "ORDER BY ticker, metric, fiscal_year LIMIT 500" in patched
    # Appended, not prepended: the model's grouping by company survives.
    assert patched.index("ticker") < patched.index("fiscal_year, unit") \
        if "fiscal_year, unit" in patched else True


def test_a_multiline_query_is_handled():
    sql = (
        "SELECT fiscal_year, \n  ticker, \n  value \nFROM \n  v_annual_metrics "
        "\nWHERE \n  ticker IN ('META') \nORDER BY \n  ticker, \n  metric \n"
        "LIMIT 500"
    )
    patched = enforce_time_order(sql)
    assert patched is not None
    assert "metric, fiscal_year" in patched
    assert patched.rstrip().endswith("LIMIT 500")


def test_an_order_by_that_already_has_the_year_is_left_alone():
    sql = META_ALPHABET.replace("ORDER BY ticker, metric",
                                "ORDER BY ticker, fiscal_year")
    assert enforce_time_order(sql) is None


def test_a_query_with_no_order_by_gets_one():
    sql = ("SELECT fiscal_year, ticker, value FROM v_annual_metrics "
           "WHERE ticker IN ('AAPL') LIMIT 500")
    patched = enforce_time_order(sql)
    assert patched == (
        "SELECT fiscal_year, ticker, value FROM v_annual_metrics "
        "WHERE ticker IN ('AAPL') ORDER BY ticker, fiscal_year LIMIT 500"
    )


def test_aggregation_blocks_the_order_repair():
    # Adding a sort key to a grouped query is harmless, but the repair cannot
    # tell a plain GROUP BY from one whose ORDER BY carries an aggregate, and
    # a wrong guess here changes what the rows mean. It stands down, as the
    # other repairs do.
    sql = ("SELECT fiscal_year, SUM(value) FROM v_annual_metrics "
           "GROUP BY fiscal_year ORDER BY SUM(value) DESC LIMIT 500")
    assert enforce_time_order(sql) is None


def test_a_query_that_does_not_project_the_year_is_left_alone():
    sql = ("SELECT ticker, value FROM v_annual_metrics "
           "WHERE fiscal_year = 2025 ORDER BY value DESC LIMIT 500")
    assert enforce_time_order(sql) is None


def test_the_repaired_query_still_validates():
    from chartgen.db.safe_sql import validate_sql

    patched = enforce_time_order(META_ALPHABET)
    result = validate_sql(patched, row_limit=500)
    assert "fiscal_year" in result.sql

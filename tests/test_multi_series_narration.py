"""A chart with two companies on it is two series, not one.

WHAT THIS GUARDS. ``summarize_series`` derives first, last, change and
percentage from a flat list of rows. With one series that is right. With two,
"first" is the first company's earliest row and "last" is the second company's
latest, so the change is arithmetic BETWEEN two companies and the percentage is
meaningless.

It was not hypothetical. Asked to compare AMD and NVIDIA gross profit across
every year, the narration read:

    "AMD ... rising from $7.9 billion in 2021 to $17.152 billion in 2025,
     marking a substantial growth rate of +1835.46%. In contrast, NVIDIA's
     gross profit ... reaching $15.3463 billion by 2025 after starting with
     $17.475 billion in 2021."

Every figure in that sentence exists in the data. The grounding check passed it
for exactly that reason, because the check verifies figures and this is a
wrong relationship between correct figures. The fix is upstream of the model:
summarise each series separately and give the top level no trajectory at all,
so the false premise is never in the prompt to begin with.
"""

from __future__ import annotations

import pytest

from chartgen.orchestrate.narrate import (
    render_data_block,
    split_by_series,
    summarize_series,
)

ROWS = []
for _year, _amd, _nvda in [(2021, 7.9e9, 17.475e9), (2022, 8.7e9, 26.0e9),
                           (2023, 10.4e9, 32.5e9), (2024, 13.6e9, 97.9e9),
                           (2025, 17.152e9, 153.5e9)]:
    ROWS.append({"ticker": "AMD", "fiscal_year": _year, "value": _amd, "unit": "USD"})
    ROWS.append({"ticker": "NVDA", "fiscal_year": _year, "value": _nvda, "unit": "USD"})

ONE_SERIES = [r for r in ROWS if r["ticker"] == "NVDA"]


def test_the_bug_reproduces_without_a_series_column():
    # Kept as a test so the failure stays visible: this is what the narration
    # was being handed.
    bad = summarize_series(ROWS, "fiscal_year", "value", ordered=True)
    assert bad["first"]["value"] == 7.9e9       # AMD's 2021
    assert bad["last"]["value"] == 153.5e9      # NVIDIA's 2025
    assert bad["pct_change"] > 1800             # between two companies


def test_each_company_is_summarised_on_its_own():
    out = summarize_series(ROWS, "fiscal_year", "value", ordered=True,
                           series="ticker")
    assert out["kind"] == "multi_series"
    assert out["n_series"] == 2
    by_name = {e["series"]: e for e in out["per_series"]}
    assert set(by_name) == {"AMD", "NVDA"}
    assert by_name["AMD"]["first"]["value"] == 7.9e9
    assert by_name["AMD"]["last"]["value"] == 17.152e9
    assert 115 < by_name["AMD"]["pct_change"] < 120
    assert by_name["NVDA"]["first"]["value"] == 17.475e9
    assert by_name["NVDA"]["last"]["value"] == 153.5e9
    assert 770 < by_name["NVDA"]["pct_change"] < 785
    assert by_name["NVDA"]["direction"] == "up"


def test_no_cross_series_trajectory_survives_at_the_top_level():
    # The keys the model would turn into a sentence must simply not be there.
    out = summarize_series(ROWS, "fiscal_year", "value", ordered=True,
                           series="ticker")
    for key in ("first", "last", "change", "pct_change", "direction",
                "peaked_mid_series"):
        assert key not in out, key


def test_a_single_series_is_unchanged_by_the_series_argument():
    without = summarize_series(ONE_SERIES, "fiscal_year", "value", ordered=True)
    with_arg = summarize_series(ONE_SERIES, "fiscal_year", "value",
                                ordered=True, series="ticker")
    assert with_arg == without
    assert with_arg["kind"] == "series"


def test_a_categorical_x_still_ranks_rather_than_trends():
    # One company per row, compared across companies: that is a ranking, and
    # the series split must not turn it into per-company trajectories.
    rows = [{"ticker": t, "value": v}
            for t, v in [("AAPL", 3.0), ("MSFT", 5.0), ("NVDA", 4.0)]]
    out = summarize_series(rows, "ticker", "value", ordered=False,
                           series="ticker")
    assert out["kind"] == "ranking"
    assert out["top"]["label"] == "MSFT"


def test_split_by_series_needs_more_than_one_group():
    assert split_by_series(ONE_SERIES, "ticker") == []
    assert len(split_by_series(ROWS, "ticker")) == 2
    assert split_by_series(ROWS, None) == []
    assert split_by_series(ROWS, "not_a_column") == []


def test_the_prompt_tells_the_model_there_is_no_single_trend():
    block = render_data_block(ROWS, "fiscal_year", "value", "USD",
                              ordered=True, series="ticker")
    assert "2 SEPARATE series" in block
    assert "no single trend across them" in block
    assert "AMD:" in block and "NVDA:" in block
    # and the dangerous line is absent
    assert "+1835" not in block
    assert "Change:" not in block


def test_grounding_can_still_find_per_series_figures():
    # check_grounding walks the summary for "value" and "pct_change" at any
    # depth, so nesting the series must not hide them and start flagging
    # correctly quoted numbers.
    from chartgen.orchestrate.narrate import check_grounding

    out = summarize_series(ROWS, "fiscal_year", "value", ordered=True,
                           series="ticker")
    ok, flags = check_grounding(
        "AMD rose from $7.9B to $17.2B, up 117.11 percent, while NVDA reached "
        "$153.5B.", ROWS, out)
    assert ok, flags

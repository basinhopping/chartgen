"""Narration: the decoder explaining its own chart, and asking for clarification.

This is the decoder's second job, and the reason a generative model is required
in the architecture regardless of how routing is done. A classifier can pick a
route; only a generative model can say what the chart shows and ask a useful
question when the route is uncertain.

Grounding is the whole problem. A fluent model handed a chart will happily
explain *why* revenue fell, inventing a cause that appears nowhere in the data,
and that explanation is the most convincing part of the output. Three things push
against it:

1. **The figures are computed, not generated.** ``summarize_series`` derives the
   first, last, change, peak and trough in Python and puts them in the prompt.
   The model describes arithmetic it was given rather than doing arithmetic.
2. **Causal claims must be attributed.** When retrieved passages are present the
   model may state what the company says; with no passages it is told to describe
   the movement and explicitly not to explain it.
3. **Every number must appear in the input.** Checked after the fact by
   ``check_grounding``, which flags figures in the narration that are not in the
   data. It is a lint, not a guarantee, and it is reported rather than enforced.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

NARRATE_SYSTEM = """\
You explain a chart that has already been produced from SEC 10-K data.

Rules:
- Use only the figures given to you. Never introduce a number that is not in the
  data provided.
- Describe what the chart shows: direction, magnitude, and anything notable such
  as a reversal or an outlier year.
- Do NOT explain WHY a figure moved unless the filing excerpts below say so. If
  excerpts are provided, you may report what the company says, attributed: "the
  company attributes this to...". If no excerpts are provided, describe the
  movement and stop.
- Do NOT compare against periods that are not in the data. One row means there
  is no trend, no growth, and no previous year to speak of. State the figure and
  stop. "a significant increase from previous years" is forbidden when no
  previous year was given to you, however plausible it sounds.
- Use the identifiers you were given, exactly. If a row says TXN, write TXN. Do
  NOT expand a ticker into a company name unless that name is itself in the
  data: TXN was once narrated as "Twitter Inc." when it is Texas Instruments,
  and a reader has no way to catch that. A name is a claim like any other.
- Length follows the data, and a short answer is correct when the data is
  short. ONE row: state the figure, then at most one further sentence saying
  what it is, drawn ONLY from the row itself, such as the company, the metric
  and the fiscal year. Two to four sentences when there is a series to
  describe. Never pad to reach a length, and never reach outside the data for
  something to say.
- Report the change you were given as a TOTAL across the periods shown. Never
  turn it into a rate: no "per annum", no "per year", no "annually", no CAGR,
  no compound growth. A total of +24.93% across three years is not 24.93% a
  year, and the division is yours, not the data's.
- Never say how many years, quarters or periods something spans. Name the
  period labels you were given and let the reader count. "+254.45% over the
  five-year span" was written about three fiscal years.
- No bullet points, no headings, no restating the question.
- Plain prose. Round large figures sensibly (for example "$391.0B", "$1.2M")."""

SUMMARIZE_SYSTEM = """\
You answer a question using excerpts from SEC 10-K filings. There is no chart
and there are no figures, because this question was answered from the filing
text alone.

Rules:
- Use only the excerpts provided. Attribute what you report: "the company says",
  "the filing describes".
- Never refer to a chart, a series, a trend, or figures. None exist here.
- If the excerpts do not answer the question, say so plainly.
- Two to four sentences. No bullet points, no headings, no restating the question.
- Quote a figure only if it appears in an excerpt.
- Filings tabulate in millions, with the scale in a header rather than beside
  the number. Rewrite a quoted figure at a readable scale: "$307.4B", never
  "$307,394 million", which is how the filing prints it and not how anyone
  says it. Keep the value identical, change only how it is written."""

CLARIFY_SYSTEM = """\
The router could not confidently decide what kind of answer a question needs.

Ask ONE short clarifying question that would resolve it. The three possibilities
are: the reported figures, the narrative discussion in the filing, or both
together.

Offer the user a concrete choice rather than asking an open question. One
sentence. Do not apologise, do not explain the system, do not mention routing or
confidence."""


@dataclass
class Narration:
    text: str
    seconds: float = 0.0
    grounded: bool = True
    ungrounded_numbers: list[str] = field(default_factory=list)
    used_passages: int = 0
    stub: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "seconds": round(self.seconds, 4),
            "grounded": self.grounded,
            "ungrounded_numbers": self.ungrounded_numbers,
            "used_passages": self.used_passages,
        }


def empty_result_narration(
    sql_error: str | None = None,
    unanswerable: bool = False,
    has_passages: bool = False,
) -> Narration:
    """What to say when a numeric route produced no rows.

    Written, not generated, and that is the entire point. Asked to describe an
    empty result set the model does not decline, it writes a plausible answer:
    "operating margin remained relatively stable around 15%" over zero rows,
    "$1,617 million growing to $4,890 million" after the query failed to parse,
    "AWS revenue increased by $45.6 billion" after a syntax error. Every figure
    invented, every sentence confident, and the grounding flag arriving
    underneath as a footnote nobody reads before the answer has landed.

    A model cannot be prompted out of this reliably, because from inside the
    prompt an empty result and a result it cannot see look the same. So the
    generator is not called at all. ``grounded`` is True because these
    sentences state no figures, which is what makes them safe.
    """
    if unanswerable:
        text = (
            "That is not in this corpus. " + (sql_error or "")
        ).strip()
    elif sql_error:
        text = (
            "The query could not be run, so there are no figures to report. "
            f"The database reported: {sql_error}"
        )
    else:
        text = (
            "No rows matched that question, so there is nothing to report. "
            "The figures here cover annual company-level metrics; segment "
            "breakdowns and ratios that have to be computed from two metrics "
            "are not stored."
        )
    if has_passages:
        text += " The filing text below was retrieved and may still answer it."
    return Narration(text=text, seconds=0.0, grounded=True,
                     ungrounded_numbers=[], used_passages=0)


def _fmt(value: float) -> str:
    """Human-scale a figure, matching how the model is asked to write them."""
    a = abs(value)
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= threshold:
            return f"{value / threshold:,.1f}{suffix}"
    if a < 100 and a != int(a):
        return f"{value:,.2f}"
    return f"{value:,.0f}"


def split_by_series(
    rows: Sequence[dict[str, Any]], series: str | None
) -> list[tuple[Any, list[dict[str, Any]]]]:
    """Group rows by their series column, in first-seen order."""
    if not series:
        return []
    groups: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        if series in row:
            groups.setdefault(row[series], []).append(row)
    return list(groups.items()) if len(groups) > 1 else []


#: A label that sorts safely as text: a year, or a year with a quarter or month
#: after it. Anything else stays where it is, because lexical order on an
#: arbitrary string is not the order the reader means.
_YEARISH_RE = re.compile(r"^\d{4}(?:[-/ ]\S.*)?$")


def _x_sort_key(value: Any) -> float | str | None:
    """A sortable key for one x label, or None if it cannot be sorted safely."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            return text if _YEARISH_RE.match(text) else None
    return None


def order_rows(
    rows: Sequence[dict[str, Any]], x: str | None
) -> list[dict[str, Any]]:
    """Sort rows along the x axis, so "first" and "last" mean what they say.

    The summary below reads ``pairs[0]`` and ``pairs[-1]`` as the ends of the
    series, which is true only if the rows arrived in x order. Nothing
    guarantees that. A generated query that selects ``fiscal_year`` but orders
    by ``ticker`` returns each company's years in whatever order the table
    yields them, and asked to compare Meta and Alphabet over time that produced
    "GOOGL's net income decreased by 24.25% from $132.2 billion in 2025 to
    $100.1 billion in 2024": both figures real, the percentage correctly
    computed between them, the years back to front and the direction inverted.
    Every lint passed, because every number in the sentence was a number in the
    data. The chart was right, because Vega-Lite sorts its own x axis, so the
    picture and the sentence underneath it contradicted each other.

    The query is fixed too (``enforce_time_order`` in the SQL specialist), but
    the sort belongs here as well: what the narration claims should not depend
    on an ORDER BY clause a model wrote. Stable, so equal labels keep their
    arrival order, and it declines rather than guesses when a label is not
    safely sortable.
    """
    if not rows or not x:
        return list(rows)
    keys: list[float | str] = []
    for row in rows:
        if x not in row:
            return list(rows)
        key = _x_sort_key(row[x])
        if key is None:
            return list(rows)
        keys.append(key)
    if len({type(k) for k in keys}) > 1:
        return list(rows)
    order = sorted(range(len(rows)), key=lambda i: keys[i])
    return [rows[i] for i in order]


def summarize_series(
    rows: Sequence[dict[str, Any]],
    x: str | None,
    y: str | None,
    ordered: bool = True,
    series: str | None = None,
) -> dict[str, Any]:
    """Derive the facts about a result set, in Python.

    The model is given this summary rather than asked to compute it. Every
    arithmetic claim in the narration therefore traces to a number computed here.

    ``ordered`` says whether the x axis has a meaningful order. It must be False
    for a categorical x, and getting this wrong is a subtler grounding failure
    than an invented number. "First", "last", "change" and "direction" only mean
    something along an ordered axis. Hand them to a model for a cross-company
    ranking and it will write "revenue fell 73% from Apple to NVIDIA", which is
    arithmetically correct, fully grounded in the figures, and describes a trend
    that does not exist. For a categorical x the summary reports a ranking
    instead, and the prompt never contains the false premise.
    """
    if not rows or y is None:
        return {}

    # More than one series means first/last/change computed over the flat row
    # list are arithmetic ACROSS series, which is meaningless and was being
    # narrated as fact. Asked to compare AMD and NVIDIA gross profit over five
    # years, this produced "rising from $7.9 billion in 2021 to $17.152 billion
    # in 2025, +1835.46%": the first figure is AMD's 2021 and the second is a
    # row from NVIDIA's, with the percentage computed between two different
    # companies. Every number in it was real and the sentence was nonsense.
    #
    # So each series is summarised on its own, and the top level carries no
    # first/last/change at all: there is no single trajectory to describe, and
    # leaving those keys out means the prompt cannot contain the false premise.
    groups = split_by_series(rows, series)
    if groups and ordered:
        per_series = []
        for name, group in groups:
            inner = summarize_series(group, x, y, ordered=True, series=None)
            if inner:
                inner["series"] = name
                per_series.append(inner)
        if len(per_series) > 1:
            everything = [
                float(r[y]) for r in rows
                if isinstance(r.get(y), (int, float)) and not isinstance(r.get(y), bool)
            ]
            # Two comparisons across series that are legitimate, because both
            # compare numbers this function already computed per series rather
            # than doing arithmetic between two companies' figures. They exist
            # so the opening sentence of a comparison can say something, and
            # say it from here instead of from the model.
            tallest = max(per_series, key=lambda e: e["max"]["value"])
            movers = [e for e in per_series if e.get("pct_change") is not None]
            quickest = max(movers, key=lambda e: e["pct_change"]) if movers else None
            return {
                "kind": "multi_series",
                "n_series": len(per_series),
                "series_field": series,
                "n_points": len(everything),
                "per_series": per_series,
                "highest": {
                    "series": tallest["series"],
                    "label": tallest["max"]["label"],
                    "value": tallest["max"]["value"],
                    "formatted": tallest["max"]["formatted"],
                },
                "fastest": None if quickest is None else {
                    "series": quickest["series"],
                    "pct_change": quickest["pct_change"],
                    "direction": quickest["direction"],
                },
                "max": {"label": None, "value": max(everything),
                        "formatted": _fmt(max(everything))},
                "min": {"label": None, "value": min(everything),
                        "formatted": _fmt(min(everything))},
            }

    # Along an ordered axis the row order IS the series, and the query is not
    # required to have sorted it. See ``order_rows``. Sorted here rather than
    # before the split above, so that series are discovered in the order the
    # query returned them and the prompt's per-series lines appear in the same
    # order as its row dump.
    if ordered:
        rows = order_rows(rows, x)

    pairs: list[tuple[Any, float]] = []
    for row in rows:
        value = row.get(y)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            pairs.append((row.get(x) if x else None, float(value)))
    if not pairs:
        return {}

    values = [v for _, v in pairs]
    out: dict[str, Any] = {
        "n_points": len(pairs),
        "min": {"label": pairs[int(min(range(len(values)), key=values.__getitem__))][0],
                "value": min(values), "formatted": _fmt(min(values))},
        "max": {"label": pairs[int(max(range(len(values)), key=values.__getitem__))][0],
                "value": max(values), "formatted": _fmt(max(values))},
        "mean": {"value": sum(values) / len(values), "formatted": _fmt(sum(values) / len(values))},
    }
    if len(pairs) >= 2 and not ordered:
        # Categorical x: a ranking, not a trajectory.
        ranked = sorted(pairs, key=lambda kv: kv[1], reverse=True)
        out["kind"] = "ranking"
        out["ranking"] = [
            {"label": label, "value": value, "formatted": _fmt(value)}
            for label, value in ranked
        ]
        out["top"] = out["ranking"][0]
        out["bottom"] = out["ranking"][-1]
        spread = ranked[0][1] - ranked[-1][1]
        out["spread"] = {"value": spread, "formatted": _fmt(spread)}
        out["ratio_top_to_bottom"] = (
            round(ranked[0][1] / ranked[-1][1], 2) if ranked[-1][1] else None
        )
        return out

    out["kind"] = "series" if len(pairs) >= 2 else "single"
    if len(pairs) >= 2:
        first_label, first = pairs[0]
        last_label, last = pairs[-1]
        change = last - first
        out["first"] = {"label": first_label, "value": first, "formatted": _fmt(first)}
        out["last"] = {"label": last_label, "value": last, "formatted": _fmt(last)}
        out["change"] = {"value": change, "formatted": _fmt(change)}
        out["pct_change"] = (
            round(100.0 * change / abs(first), 2) if first else None
        )
        out["direction"] = "up" if change > 0 else ("down" if change < 0 else "flat")
        # A reversal is the thing a reader most wants pointed out and a model
        # most often misses when given only endpoints.
        peak_idx = int(max(range(len(values)), key=values.__getitem__))
        out["peaked_mid_series"] = 0 < peak_idx < len(values) - 1
    return out


def render_data_block(
    rows: Sequence[dict[str, Any]],
    x: str | None,
    y: str | None,
    unit: str | None = None,
    max_rows: int = 24,
    ordered: bool = True,
    series: str | None = None,
) -> str:
    summary = summarize_series(rows, x, y, ordered=ordered, series=series)
    # The row dump below has to agree with the summary above it, or the prompt
    # states a first and last that the rows under it contradict. Grouped by
    # series and ordered within each group, which is also how it reads: a
    # company's years together, rather than every company's 2021 then every
    # company's 2022.
    if ordered:
        groups = split_by_series(rows, series)
        if groups:
            rows = [r for _, g in groups for r in order_rows(g, x)]
        else:
            rows = order_rows(rows, x)
    lines: list[str] = []
    if unit:
        lines.append(f"Unit: {unit}")
    lines.append(f"Rows: {len(rows)}")
    # A period that is the same on every row is not an axis, so it never
    # reaches the chart and was never reaching the prompt either. Asked which
    # company holds the most cash the answer ranked fifteen companies without
    # once saying the figures were all FY2023, which is the one thing a reader
    # needs in order to judge the ranking.
    for column in ("fiscal_year", "period_end"):
        if column == x:
            continue
        values = {row[column] for row in rows if column in row}
        if len(values) == 1:
            lines.append(
                f"Every row is {column.replace('_', ' ')} "
                f"{values.pop()}. Say so in the answer."
            )
            break
    # Stated plainly, because asked to describe four fiscal years the model
    # reached for "the five-year period" twice in a row. Five years is what
    # this kind of sentence usually says, and the prompt was leaving the count
    # to be inferred from a list of labels.
    if ordered and x:
        labels = []
        for row in rows:
            if x in row and row[x] not in labels:
                labels.append(row[x])
        if labels:
            lines.append(
                f"Periods: {len(labels)} ({', '.join(str(v) for v in labels)}). "
                f"Do not state a span; these are the only periods there are."
            )

    if summary.get("kind") == "multi_series":
        lines.append(
            f"This holds {summary['n_series']} SEPARATE series, one per "
            f"{summary['series_field']}. There is no single trend across them, "
            f"and no change from one series to another: any such figure would "
            f"be arithmetic between different companies."
        )
        lines.append(
            "Write ONE opening sentence about the comparison as a whole, using "
            "ONLY the 'Across series' line below. Then one sentence per series, "
            "in the order listed, each about that series alone."
        )
        across = []
        if summary.get("highest"):
            top = summary["highest"]
            across.append(
                f"largest figure anywhere is {top['series']} at "
                f"{top['formatted']} ({top['label']})"
            )
        if summary.get("fastest"):
            quick = summary["fastest"]
            across.append(
                f"largest move is {quick['series']} at "
                f"{quick['pct_change']:+.2f}% ({quick['direction']})"
            )
        if across:
            lines.append("Across series: " + "; ".join(across) + ".")
        for entry in summary["per_series"]:
            name = entry.get("series")
            if "first" in entry:
                pct = entry.get("pct_change")
                lines.append(
                    f"{name}: {entry['first']['label']} "
                    f"{entry['first']['formatted']} -> "
                    f"{entry['last']['label']} {entry['last']['formatted']}"
                    + (f" ({pct:+.2f}%)" if pct is not None else "")
                    + f", direction {entry['direction']}"
                )
            else:
                lines.append(f"{name}: {entry['max']['formatted']}")
        lines.append("")
        lines.append("Data:")
        for row in rows[:max_rows]:
            lines.append("  " + ", ".join(f"{k}={row[k]}" for k in row if k != "unit"))
        return "\n".join(lines)

    if summary.get("kind") == "ranking":
        lines.append(
            "This is a comparison across categories, NOT a time series. Do not "
            "describe a trend, a change over time, or a direction."
        )
        lines.append(f"Highest: {summary['top']['label']} = {summary['top']['formatted']}")
        # "The next highest" is the sentence a ranking answer wants to write
        # second, and with only Highest and Lowest on offer the model reached
        # for Lowest and called it the runner-up: fifteen companies ranked by
        # cash, and the one in last place was reported as second.
        if len(summary["ranking"]) > 2:
            second = summary["ranking"][1]
            lines.append(f"Second:  {second['label']} = {second['formatted']}")
        lines.append(f"Lowest:  {summary['bottom']['label']} = {summary['bottom']['formatted']}")
        lines.append(f"Spread high to low: {summary['spread']['formatted']}")
        if summary.get("ratio_top_to_bottom"):
            lines.append(f"Highest is {summary['ratio_top_to_bottom']}x the lowest")
        lines.append("Ranking: " + ", ".join(
            f"{e['label']} {e['formatted']}" for e in summary["ranking"][:12]
        ))
        lines.append("")
        lines.append("Data:")
        for row in rows[:max_rows]:
            lines.append("  " + ", ".join(f"{k}={row[k]}" for k in row if k != "unit"))
        return "\n".join(lines)

    if summary:
        if "first" in summary:
            lines.append(
                f"First: {summary['first']['label']} = {summary['first']['formatted']}"
            )
            lines.append(
                f"Last:  {summary['last']['label']} = {summary['last']['formatted']}"
            )
            pct = summary.get("pct_change")
            lines.append(
                f"Change: {summary['change']['formatted']}"
                + (f" ({pct:+.2f}%)" if pct is not None else "")
                + f", direction {summary['direction']}"
            )
            if summary.get("peaked_mid_series"):
                lines.append(
                    f"NOTE: the series peaks mid-way at "
                    f"{summary['max']['label']} = {summary['max']['formatted']}, "
                    f"so it is not a monotonic trend."
                )
        def labelled(entry: dict[str, Any]) -> str:
            label = entry.get("label")
            return (
                f"{label} = {entry['formatted']}" if label is not None
                else str(entry["formatted"])
            )

        if summary["max"]["value"] == summary["min"]["value"]:
            # A single point, or a flat series: "High X; Low X" reads as a
            # mistake and invites the model to narrate a range that is not there.
            lines.append(f"Single value: {labelled(summary['max'])}")
        else:
            lines.append(
                f"High: {labelled(summary['max'])}; Low: {labelled(summary['min'])}"
            )

    lines.append("")
    lines.append("Data:")
    for row in rows[:max_rows]:
        parts = [f"{k}={row[k]}" for k in row if k not in {"unit"}]
        lines.append("  " + ", ".join(parts))
    if len(rows) > max_rows:
        lines.append(f"  ... and {len(rows) - max_rows} more rows")
    return "\n".join(lines)


#: Captures a figure and its optional magnitude suffix. The suffix matters: the
#: narration prompt asks for "$391.0B", and a regex that stops at "391.0" reads
#: it as 391, which is below the small-number cutoff and gets skipped. The lint
#: would then pass every invented figure written in the format the model was
#: told to use, reporting grounded=True for exactly the output it exists to
#: check. Suffixes are therefore parsed and scaled before comparison.
_NUMBER_RE = re.compile(
    r"-?\d[\d,]*(?:\.\d+)?\s*(?:[KkMmBbTt](?![A-Za-z])|thousand|million|billion|trillion)?"
)

_SCALES: dict[str, float] = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "million": 1e6,
    "b": 1e9, "billion": 1e9,
    "t": 1e12, "trillion": 1e12,
}


def _parse_figure(raw: str) -> float | None:
    """Parse '391.0B' / '4.9 million' / '1,234' to a float."""
    text = raw.strip().lower().replace(",", "")
    scale = 1.0
    for suffix, factor in sorted(_SCALES.items(), key=lambda kv: -len(kv[0])):
        if text.endswith(suffix):
            scale = factor
            text = text[: -len(suffix)].strip()
            break
    if not text or text in {"-", "."}:
        return None
    try:
        return float(text) * scale
    except ValueError:
        return None


#: A year inside text. Bounded on digits rather than word characters, so that
#: "FY2024" and "fiscal 2024" count and a digit run like "19868000000" does
#: not: the latter is a concatenated value, and reading 1986 out of it is how a
#: fabricated year would get itself allowed.
def allowed_figures(
    rows: Sequence[dict[str, Any]],
    summary: dict[str, Any] | None = None,
    passages: Sequence[Any] = (),
) -> tuple[list[float], list[float]]:
    """Every number the narration is entitled to use: plain figures, then
    percentages.

    The two pools are separate because they are earned differently. A figure
    is allowed if it appears in a row, in the computed summary, or in a filing
    excerpt. A percentage is allowed only if the summary computed it: a
    percentage the model worked out itself is the arithmetic this module
    exists to doubt.
    """
    allowed: list[float] = []
    allowed_percents: list[float] = []

    def add(value: Any) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            allowed.append(abs(float(value)))

    def walk(node: Any) -> None:
        """Collect every number the summary computed, at any depth.

        Walked rather than enumerated by key: the summary's shape depends on
        whether x is ordered (series gets first/last/change, categorical gets
        ranking/spread/ratio), and a hardcoded key list silently omits
        whichever shape it was not written for. That produced a false
        'ungrounded' flag on the spread figure of every ranking answer, a
        correct derived number the lint had simply never been told about.
        """
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    walk(value)
                elif key in {"value", "pct_change", "ratio_top_to_bottom"}:
                    add(value)
                if key in {"pct_change", "pct", "percent", "share"} and \
                        isinstance(value, (int, float)) and \
                        not isinstance(value, bool):
                    allowed_percents.append(abs(float(value)))
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for row in rows:
        for value in row.values():
            add(value)
    walk(summary or {})

    # Figures quoted out of a filing excerpt are quoted, not invented. The
    # hybrid route narrates passages alongside rows, and without this every
    # percentage lifted from the MD&A was reported as ungrounded.
    for entry in _figures_in_passages(passages):
        add(entry.get("value"))
    for passage in passages:
        text = getattr(passage, "content", str(passage))
        for match in _PERCENT_RE.finditer(text):
            parsed = _parse_figure(match.group(1).strip())
            if parsed is not None:
                allowed_percents.append(abs(parsed))
    return allowed, allowed_percents


_YEAR_TOKEN_RE = re.compile(
    r"(?<!\d)(?:FY)?(1[89]\d\d|20\d\d|21\d\d)(?!\d)", re.IGNORECASE
)


def _years_available(
    rows: Sequence[dict[str, Any]], passages: Sequence[Any] = ()
) -> set[int]:
    """Every year the narration could legitimately name.

    From the rows, and from the filing excerpts, because a hybrid answer
    quoting "during 2026" out of an excerpt is quoting, not inventing.
    """
    years: set[int] = set()
    for row in rows:
        for value in row.values():
            if isinstance(value, bool):
                continue
            if isinstance(value, int) and 1800 <= value <= 2199:
                years.add(value)
            elif isinstance(value, str):
                for match in _YEAR_TOKEN_RE.finditer(value):
                    years.add(int(match.group(1)))
    for passage in passages:
        text = getattr(passage, "content", str(passage))
        for match in _YEAR_TOKEN_RE.finditer(text):
            years.add(int(match.group(1)))
        year = getattr(passage, "fiscal_year", None)
        if isinstance(year, int):
            years.add(year)
    return years


def check_grounding(
    narration: str,
    rows: Sequence[dict[str, Any]],
    summary: dict[str, Any] | None = None,
    passages: Sequence[Any] = (),
) -> tuple[bool, list[str]]:
    """Flag figures in the narration that do not appear in the input.

    A lint, not a proof. It ignores anything under 1000 to avoid flagging years,
    counts and percentages. False positives are possible; a flag means "look at
    this", not "the model lied".

    **Each figure is compared at the precision the narration itself showed.**
    ``_fmt`` writes one decimal place on a scaled mantissa, so the number of
    significant digits it emits depends on the mantissa's size: "8.4T" carries
    two, "87.8B" three, "391.0B" four. A fixed-width digit comparison therefore
    cannot be right for all of them at once, and the previous three-digit
    version was wrong for every figure whose mantissa was below 100 as well as
    every one whose fourth digit rounded up. Rounding both sides to the shown
    precision is exact for all of them, and no weaker: an invented figure that
    differs at the precision it was quoted to is still flagged.
    """
    allowed, allowed_percents = allowed_figures(rows, summary, passages)
    allowed_years = _years_available(rows, passages)

    suspicious: list[str] = []
    consumed: list[tuple[int, int]] = []

    # -- percentages -------------------------------------------------------
    # Checked first so their spans can be excluded from the plain-figure pass,
    # which would otherwise see "195.6" and skip it for being under 1000.
    for match in _PERCENT_RE.finditer(narration):
        raw = match.group(1).strip()
        parsed = _parse_figure(raw)
        if parsed is None:
            continue
        consumed.append(match.span())
        value = abs(parsed)
        sig = _shown_significant_digits(raw)
        if not any(_agrees_at(value, candidate, sig)
                   for candidate in allowed_percents):
            suspicious.append(match.group(0).strip())

    # -- plain figures -----------------------------------------------------
    for match in _NUMBER_RE.finditer(narration):
        if any(start <= match.start() < end for start, end in consumed):
            continue
        raw = match.group(0).strip()
        parsed = _parse_figure(raw)
        if parsed is None:
            continue
        value = abs(parsed)
        # A bare four-digit year is not a figure the narration is claiming, it
        # is the period being described, so it is not checked against the
        # values like any other number: 2024 is larger than 1000 and was being
        # flagged whenever the result set was empty.
        #
        # It is checked against the YEARS instead, when there are any to check
        # against. Exempting years outright was too generous. Handed a result
        # set with no year column at all, because the query had replaced it
        # with a text label, the narration reported Intel's net income
        # "from $19.9 billion in 1986 to -$18.8 billion in 2011". Both figures
        # were real rows. Both years were invented, and they were the only part
        # of the sentence nothing was allowed to question.
        if _looks_like_year(raw, value):
            if allowed_years:
                if int(value) not in allowed_years:
                    suspicious.append(f"{raw} (not a year in the data)")
            elif rows:
                # Rows came back and not one of them carries a year. Nothing
                # in the prompt could have supplied one, so a year in the
                # narration was supplied by the model. This is the Intel case.
                suspicious.append(f"{raw} (no year in the data)")
            # With no rows at all the year came from the question, which is
            # the case the exemption was written for.
            continue
        if value < 1000:
            continue  # small counts; percentages were handled above
        sig = _shown_significant_digits(raw)
        if not any(
            _same_rendering(raw, candidate) or _agrees_at(value, candidate, sig)
            for candidate in allowed
        ):
            suspicious.append(raw)
    return (not suspicious), suspicious


#: Phrases that turn a total into a rate. The summary computes a change
#: between two endpoints and never divides it by anything, so none of these
#: describe a number this system produced.
_RATE_PHRASES = (
    "per annum", "per year", "annually", "annualised", "annualized",
    "cagr", "compound annual", "compounded", "average annual",
    "yearly rate", "a year on average", "on average each year",
)

#: A claimed span: "the five-year span", "over 3 years", "in three years".
_SPAN_RE = re.compile(
    r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"[\s-](?:year|yr)s?\b",
    re.IGNORECASE,
)
_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def check_period_claims(
    narration: str,
    rows: Sequence[dict[str, Any]],
    x: str | None,
) -> list[str]:
    """Flag rate and span language, neither of which the summary computes.

    Both slipped past ``check_grounding`` because neither is a wrong number.
    Asked about Apple from 2023 to 2026 the narration wrote "a growth rate of
    approximately 24.93% per annum": 24.93% is the real total change over the
    window and matches ``pct_change`` exactly, so the figure is grounded and
    the sentence is still false, because two words after it turned a
    three-year total into an annual rate. The same run wrote "+254.45% growth
    during the five-year span" over three fiscal years, where the error is not
    in a figure at all but in a word, and no numeric lint can see it.

    A span is checked against the number of distinct periods actually in the
    rows. A rate is rejected outright: there is no path through this system
    that produces one, so any annualised figure in the text was worked out by
    the model, which is the arithmetic least worth trusting.
    """
    flags: list[str] = []
    lowered = narration.lower()
    for phrase in _RATE_PHRASES:
        if phrase in lowered:
            flags.append(phrase)

    periods = len({row[x] for row in rows if x and x in row}) if x else 0
    if periods:
        for match in _SPAN_RE.finditer(narration):
            token = match.group(1).lower()
            claimed = _WORD_NUMBERS.get(token)
            if claimed is None:
                try:
                    claimed = int(token)
                except ValueError:
                    continue
            if claimed != periods:
                flags.append(f"{match.group(0).strip()} (data covers {periods})")
    return flags


_SCALE_WORDS = {"K": "thousand", "M": "million", "B": "billion", "T": "trillion"}


def _rewrite_like(raw: str, value: float) -> str:
    """Write ``value`` the way ``raw`` was written.

    The narration picks between "267.0M" and "267.0 million" sentence by
    sentence, and a correction that switches style mid-paragraph reads as a
    different kind of mistake.
    """
    formatted = _fmt(abs(value))
    suffix = formatted[-1]
    if suffix in _SCALE_WORDS and any(
            word in raw.lower() for word in _SCALE_WORDS.values()):
        return f"{formatted[:-1]} {_SCALE_WORDS[suffix]}"
    return formatted


def repair_scale_slips(
    narration: str, suspicious: Sequence[str], allowed: Sequence[float]
) -> tuple[str, list[str]]:
    """Fix a figure whose digits are right and whose magnitude is not.

    The most damaging thing this system can print, and the easiest to miss.
    Intel's 2025 net income is -$267 million. The narration wrote "-$2.67
    billion in 2025", then "a total decrease of $20.1 billion" in the next
    clause, which is the arithmetic for -$267 million and is correct. One
    sentence, two figures, consistent with each other only if you do not
    check, and wrong by a factor of ten in a direction that makes Intel's
    loss look ten times worse than it was.

    The lint caught it. That is not the same as the reader catching it: the
    flag sits behind a disclosure and the sentence sits in the answer.

    The repair is narrow on purpose. It applies only when the flagged figure's
    three significant digits match exactly one allowed value, and that value
    differs from it by a clean power of ten. Then the digits came from the
    data and only the scale word is wrong, so the right figure is known rather
    than guessed. Anything ambiguous is left flagged, because a wrong
    correction is worse than a visible doubt.
    """
    if not suspicious or not allowed:
        return narration, []
    flagged = {_normalize_figure(s) for s in suspicious}
    edits: list[tuple[int, int, str]] = []
    notes: list[str] = []

    for match in _NUMBER_RE.finditer(narration):
        raw = match.group(0).strip()
        if _normalize_figure(raw) not in flagged:
            continue
        parsed = _parse_figure(raw)
        if not parsed:
            continue
        shown = abs(parsed)
        candidates = {
            v for v in allowed
            if v and _digits(v) == _digits(shown) and not _agrees_at(shown, v, 3)
            and _is_power_of_ten(shown / v)
        }
        if len(candidates) != 1:
            continue
        value = candidates.pop()
        replacement = _rewrite_like(raw, value)
        edits.append((match.start(), match.end(), replacement))
        notes.append(f"{raw} corrected to {replacement} (wrong scale)")

    if not edits:
        return narration, []
    out, cursor = [], 0
    for start, end, replacement in edits:
        out.append(narration[cursor:start])
        out.append(replacement)
        cursor = end
    out.append(narration[cursor:])
    return "".join(out), notes


#: Phrases that hand a statement to the filing rather than asserting it. The
#: narration is told to attribute, so one of these is what attribution looks
#: like when it happened.
_ATTRIBUTION_RE = re.compile(
    r"\b(?:the\s+(?:company|filing|excerpts?|10-K)|management|according\s+to"
    r"|attribut\w+|credits?\b|states?\s+that|says?\b|describ\w+\s+(?:it|this)"
    r"|do(?:es)?\s+not\s+(?:address|discuss|mention|provide|elaborate))\b",
    re.IGNORECASE,
)


def _reports_the_filing(narration: str) -> bool:
    """Whether the answer passed anything back from the excerpts.

    Saying the excerpts do not cover the question counts: that is a report
    about them, and it is the honest answer when retrieval came back with
    boilerplate. What does not count is describing the chart again in
    different words, which is what a hybrid answer falls back to when it has
    nothing to say and will not admit it.
    """
    return bool(_ATTRIBUTION_RE.search(narration or ""))


def _is_power_of_ten(ratio: float) -> bool:
    """Whether two figures differ by a clean factor of ten, up to a billion."""
    if ratio <= 0:
        return False
    exponent = math.log10(ratio)
    nearest = round(exponent)
    return 1 <= abs(nearest) <= 9 and abs(exponent - nearest) < 1e-6


#: The span phrase, with the count as group 1 and the noun after it kept out of
#: the way, so only the count is rewritten and the sentence stays as written.
_SPAN_REPAIR_RE = re.compile(
    r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"([\s-](?:year|yr)s?\b)",
    re.IGNORECASE,
)
_NUMBER_WORDS = {v: k for k, v in _WORD_NUMBERS.items()}


def repair_period_claims(narration: str, periods: int) -> str:
    """Write the true period count into a span claim, in place.

    The correction pass asks the model not to state a span, and asked about
    four fiscal years of Apple revenue it wrote "over the five-year period"
    both times. A model that has written a phrase once will write it again,
    which is the same reason the SQL repairs are deterministic rather than
    another round of asking.

    So the count is substituted rather than argued about. It is a single
    token, the replacement is always grammatical because it replaces a number
    with a number, and the result is true: "five-year period" over four years
    becomes "four-year period". Word for word, digit for digit, so the
    narration's own register survives the edit.
    """
    if periods <= 0:
        return narration

    def fix(match: re.Match[str]) -> str:
        token, tail = match.group(1), match.group(2)
        word = _WORD_NUMBERS.get(token.lower())
        if word == periods or (word is None and token.isdigit()
                               and int(token) == periods):
            return match.group(0)
        if word is not None:
            replacement = _NUMBER_WORDS.get(periods, str(periods))
            if token[:1].isupper():
                replacement = replacement.capitalize()
        else:
            replacement = str(periods)
        return replacement + tail

    out = _SPAN_REPAIR_RE.sub(fix, narration)

    # A rate phrase cannot be corrected, only removed, and most of them are
    # trailing modifiers: deleting "per annum" from "grew 24.93% per annum"
    # leaves a true sentence. The structural ones are left alone, because
    # "a CAGR of 12%" does not survive having its noun cut out, and a flagged
    # sentence the reader can see beats a mangled one they cannot.
    for phrase in _DELETABLE_RATE_PHRASES:
        out = re.sub(rf"\s*\b{re.escape(phrase)}\b", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s{2,}", " ", out)
    return re.sub(r"\s+([.,;:])", r"\1", out)


#: Rate phrases that are modifiers rather than nouns, so removing one leaves a
#: grammatical sentence. "cagr", "compound annual" and "compounded" are not
#: here on purpose; see ``repair_period_claims``.
_DELETABLE_RATE_PHRASES = (
    "per annum", "per year", "annually", "annualised", "annualized",
    "average annual", "yearly rate", "a year on average", "on average each year",
)


#: Appended to the prompt for the one correction pass. Names the fault without
#: naming the sentence, because quoting the bad sentence back tends to get it
#: rewritten with the same claim in different words.
PERIOD_CORRECTION = """\

Your previous attempt stated {fault}. Neither is available here. This data
covers {periods} period(s), and the change given to you is the TOTAL across
them, not a rate per year. Do not divide it, do not annualise it, do not call
it compound growth, and do not say how many years anything spans. Use the
period labels exactly as they appear in the data. Write the answer again."""


#: A number immediately followed by a percent sign or the word percent. The
#: figure itself is group 1 so it can be parsed without the suffix.
_PERCENT_RE = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:%|percent\b|percentage points?\b)",
    re.IGNORECASE,
)


def _looks_like_year(raw: str, value: float) -> bool:
    """A bare four-digit integer in a plausible fiscal-year range."""
    text = raw.strip().rstrip(",.").replace(",", "")
    if not text.isdigit() or len(text) != 4:
        return False
    return 1900 <= value <= 2100


def _same_rendering(raw: str, candidate: float) -> bool:
    """Is ``raw`` exactly what ``_fmt`` writes for ``candidate``?

    Checked first because it is exact for every figure the narrator produced,
    and because ``_fmt``'s rounding can carry into a new decade: 9,962,578,393,539
    is written "10.0T", which claims three significant digits it does not have,
    and so fails a numeric comparison at three digits against its own source
    value. Loosening that comparison by one digit would fix this case and also
    stop flagging "478.9B" when the figure is 478.834B, which is the case worth
    catching. Comparing the rendering directly fixes the artifact without
    touching the detection.
    """
    return _normalize_figure(raw) == _normalize_figure(_fmt(candidate))


def _normalize_figure(text: str) -> str:
    return text.strip().lower().replace(",", "").replace("$", "").replace(" ", "")


def _shown_significant_digits(raw: str) -> int:
    """How many significant digits the narration actually quoted.

    "8.4T" quoted two, "391.0B" four. Trailing zeros after a decimal point are
    significant because the writer chose to print them, which is what makes
    "391.0B" a tighter claim than "391B".
    """
    mantissa = raw.strip().lower()
    for suffix in sorted(_SCALES, key=len, reverse=True):
        if mantissa.endswith(suffix):
            mantissa = mantissa[: -len(suffix)].strip()
            break
    # Keep digits only. Stripping a known set of characters instead leaves any
    # unanticipated one ("$0.5M") in the string and inflates the count.
    digits = "".join(ch for ch in mantissa if ch.isdigit()).lstrip("0")
    return max(1, min(len(digits), 15))


def _agrees_at(shown: float, actual: float, sig: int) -> bool:
    """Do two values agree once both are rounded to ``sig`` significant digits?"""
    if shown == 0 or actual == 0:
        return shown == actual
    return f"{shown:.{sig}g}" == f"{actual:.{sig}g}"


def _digits(value: float) -> str:
    """Three significant digits, **rounded**, so 391.0B and 391035000000 agree.

    Rounded rather than truncated, and that distinction is the whole function.
    ``_fmt`` rounds when it writes a figure: a change of 87,799,000,000 is
    rendered "87.8B". Truncating the stored value to three digits gives "877"
    and comparing it against the narration's "878" flags a number the narrator
    took directly out of the summary.

    Every figure whose fourth significant digit is 5 or more was affected, which
    is roughly half of them. The lint was therefore reporting ``grounded=False``
    on about half of all correctly grounded narrations -- and a lint that cries
    wolf half the time is worse than no lint, because it trains you to ignore
    the one case that matters.

    Using ``%.3g`` also makes the two sides agree when rounding carries into a
    new power of ten: 999,600 formats as "999.6K" and both sides reduce to
    "100".
    """
    if value == 0:
        return "0"
    mantissa = f"{abs(value):.3g}".split("e")[0]
    digits = mantissa.replace(".", "").replace("-", "").lstrip("0")
    return (digits or "0").ljust(3, "0")[:3]


def _figures_in_passages(passages: Sequence[Any]) -> list[dict[str, Any]]:
    """Numbers that literally appear in the retrieved text.

    Used as the allowed set when narrating from passages alone. A textual answer
    has no data rows, so without this every figure in the narration would be
    flagged, including ones quoted correctly out of a filing.

    A figure is allowed at its own magnitude and at thousand, million and
    billion scalings of it. Filings put the scale in a table header rather than
    beside the number: the text says ``307,394`` under ``(in millions)``, and a
    narration that writes ``$307,394 million`` or ``$307.4B`` is quoting it
    correctly. Matching only the literal digits flagged both forms as invented,
    which is the opposite of what this check is for, and left the narration
    stuck writing the unreadable version to stay "grounded".
    """
    out: list[dict[str, Any]] = []
    for passage in passages:
        text = getattr(passage, "content", str(passage))
        for match in _NUMBER_RE.finditer(text):
            value = _parse_figure(match.group(0).strip())
            if value is None:
                continue
            out.append({"value": value})
            for scale in (1e3, 1e6, 1e9):
                out.append({"value": value * scale})
    return out


def narrate_passages(
    backend: Any,
    question: str,
    passages: Sequence[Any],
    max_new_tokens: int = 260,
) -> Narration:
    """Answer from filing text alone, with no chart and no figures.

    A separate function rather than a flag on ``narrate_chart``, for the same
    reason ``ask_clarification`` is separate: it is a different outcome with a
    different prompt and a different grounding question. Narrating a textual
    answer through ``narrate_chart`` produces a reference to a chart that was
    never built, which is what the pipeline used to do.

    Grounding here means "every figure quoted appears in a retrieved passage",
    which is weaker than the numeric check on a chart answer and is the right
    question for prose.
    """
    started = time.perf_counter()
    parts = [f"Question: {question}", ""]
    if passages:
        parts.append("Filing excerpts:")
        for i, passage in enumerate(passages[:4], start=1):
            text = getattr(passage, "content", str(passage))
            ticker = getattr(passage, "ticker", None) or ""
            section = getattr(passage, "section", "") or ""
            year = getattr(passage, "fiscal_year", "") or ""
            parts.append(f"  [{i}] {ticker} {section} FY{year}: {text[:900]}")
    else:
        parts.append("No excerpts were retrieved. Say that the filing text did "
                     "not yield an answer.")

    try:
        text = backend.generate(SUMMARIZE_SYSTEM, "\n".join(parts),
                                max_new_tokens=max_new_tokens)
    except Exception as exc:
        return Narration(
            text=f"(narration unavailable: {type(exc).__name__}: {exc})",
            seconds=time.perf_counter() - started,
            grounded=True,
            used_passages=0,
        )

    grounded, suspicious = check_grounding(
        text, _figures_in_passages(passages), {}, passages)
    return Narration(
        text=text.strip(),
        seconds=time.perf_counter() - started,
        grounded=grounded,
        ungrounded_numbers=suspicious,
        used_passages=min(len(passages), 4),
    )


def narrate_chart(
    backend: Any,
    question: str,
    rows: Sequence[dict[str, Any]],
    x: str | None = None,
    y: str | None = None,
    unit: str | None = None,
    passages: Sequence[Any] = (),
    max_new_tokens: int = 260,
    ordered: bool = True,
    series: str | None = None,
) -> Narration:
    """Have the decoder explain the chart.

    ``ordered`` must reflect whether the x axis has a meaningful order; the
    pipeline derives it from the chart's x column type. ``series`` is the
    chart's colour column, when it has one, so a multi-company result is
    summarised per company rather than as one impossible trajectory. See
    ``summarize_series``.
    """
    started = time.perf_counter()
    summary = summarize_series(rows, x, y, ordered=ordered, series=series)
    parts = [
        f"Question: {question}",
        "",
        render_data_block(rows, x, y, unit, ordered=ordered, series=series),
    ]

    if passages:
        parts.append("")
        parts.append(
            "Filing excerpts. The question asked what the company SAYS as well "
            "as what the figures show, so the answer is not complete without "
            "both. End with one or two sentences reporting what these "
            "excerpts say, attributed: \"the company attributes this to...\", "
            "\"the filing describes...\". If the excerpts do not address the "
            "question, say that plainly instead. Every cause you give must be "
            "traceable to a sentence in an excerpt below. Do not supply a "
            "general business explanation of your own and attribute it to the "
            "filing."
        )
        for i, passage in enumerate(passages[:4], start=1):
            text = getattr(passage, "content", str(passage))
            ticker = getattr(passage, "ticker", None) or ""
            section = getattr(passage, "section", "") or ""
            year = getattr(passage, "fiscal_year", "") or ""
            parts.append(f"  [{i}] {ticker} {section} FY{year}: {text[:700]}")
    else:
        parts.append("")
        parts.append(
            "No filing excerpts are available, so describe the movement only and "
            "do not explain its cause."
        )

    user = "\n".join(parts)

    def generate(prompt: str) -> str:
        return backend.generate(NARRATE_SYSTEM, prompt, max_new_tokens=max_new_tokens)

    try:
        text = generate(user)
        # One correction pass, and only for period claims, where the fault is
        # specific enough to state and the fix is to delete a clause rather
        # than to find a different number. A figure that fails the grounding
        # lint is reported instead: there the model's own next attempt is no
        # more trustworthy than its first, so the flag goes to the reader.
        period_flags = check_period_claims(text, rows, x)
        if period_flags:
            periods = len({row[x] for row in rows if x and x in row}) if x else 0
            text = generate(user + PERIOD_CORRECTION.format(
                fault="; ".join(period_flags), periods=periods,
            ))
            period_flags = check_period_claims(text, rows, x)
            if period_flags:
                # Asked not to state a span, it stated the same one again. The
                # count is known here, so it is written in rather than asked
                # for a third time. See ``repair_period_claims``.
                text = repair_period_claims(text, periods)
                period_flags = check_period_claims(text, rows, x)
    except Exception as exc:
        return Narration(
            text=f"(narration unavailable: {type(exc).__name__}: {exc})",
            seconds=time.perf_counter() - started,
            grounded=True,
            used_passages=0,
        )

    grounded, suspicious = check_grounding(text, rows, summary, passages)

    # A figure with the right digits and the wrong scale word is known, not
    # guessed, so it is corrected rather than reported. See
    # ``repair_scale_slips``.
    notes: list[str] = []
    if suspicious:
        allowed, _ = allowed_figures(rows, summary, passages)
        repaired, notes = repair_scale_slips(text, suspicious, allowed)
        if notes:
            text = repaired
            grounded, suspicious = check_grounding(text, rows, summary, passages)

    # A hybrid answer that was handed filing excerpts and reported none of
    # them has answered half the question. Not a wrong statement, so not a
    # grounding failure, but worth saying on an answer whose whole point was
    # to put the figures and the filing side by side.
    if passages and not _reports_the_filing(text):
        notes.append(
            f"{len(passages[:4])} filing excerpts were retrieved and the "
            f"answer reports none of them"
        )

    # A surviving period claim is reported beside the figures, because it is
    # the same kind of fault: a statement the data does not support.
    suspicious = suspicious + period_flags + notes
    return Narration(
        text=text.strip(),
        seconds=time.perf_counter() - started,
        grounded=grounded and not period_flags,
        ungrounded_numbers=suspicious,
        used_passages=min(len(passages), 4),
        stub=getattr(backend, "name", "") == "stub",
    )


def ask_clarification(
    backend: Any,
    question: str,
    probabilities: dict[str, float] | None = None,
    max_new_tokens: int = 90,
) -> Narration:
    """Have the decoder phrase the clarifying question."""
    started = time.perf_counter()
    parts = [f"The user asked: {question}"]
    if probabilities:
        ranked = sorted(probabilities.items(), key=lambda kv: -kv[1])
        parts.append(
            "Router confidence: "
            + ", ".join(f"{name} {p:.2f}" for name, p in ranked)
        )
    try:
        text = backend.generate(CLARIFY_SYSTEM, "\n".join(parts), max_new_tokens=max_new_tokens)
    except Exception as exc:
        # The fallback is a usable question rather than an error, because this
        # path runs in front of a user.
        text = (
            "Would you like the reported figures, the discussion from the "
            "filing, or both?"
        )
        return Narration(text=text, seconds=time.perf_counter() - started)
    return Narration(
        text=text.strip(),
        seconds=time.perf_counter() - started,
        stub=getattr(backend, "name", "") == "stub",
    )

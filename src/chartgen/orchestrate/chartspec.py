"""Building the chart specification.

Design decision worth defending: the model chooses the *mark type and title*, and
code builds the Vega-Lite specification around them.

The obvious alternative is to have the decoder emit a complete Vega-Lite JSON
document. In practice that fails often and in annoying ways: a missing
``$schema``, an encoding channel pointed at a column that is not in the result
set, ``"quantitative"`` on a text field, a trailing comma. Each failure needs a
retry, and a retry costs a full generation. Meanwhile the *useful* judgement in a
chart spec is small: is this a time series or a comparison, and what should the
title say. That part a model does well.

So the split follows what each side is reliable at. The model picks the mark and
the title. The builder reads the actual result columns and their types, picks
encodings that are guaranteed to reference real fields, and emits a spec that is
valid by construction. The chart cannot fail to render because of a generation
error, and when the model is unavailable the deterministic fallback still
produces a correct chart.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

VEGA_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"

MARKS = ("line", "bar", "point", "area")


@dataclass
class ColumnInfo:
    name: str
    vega_type: str  # quantitative | temporal | ordinal | nominal
    n_unique: int
    is_numeric: bool
    #: Longest value as text. An axis label is short and repeats; a long
    #: distinct string per row is a sentence. See ``_looks_like_prose``.
    max_len: int = 0


@dataclass
class ChartSpec:
    spec: dict[str, Any]
    mark: str
    x: str | None
    y: str | None
    color: str | None
    reason: str
    warnings: list[str] = field(default_factory=list)
    #: Vega-Lite type of the x column, or None when there is no x. The narration
    #: layer needs it to decide whether "change over the period" is a meaningful
    #: statement about this data.
    x_type: str | None = None

    @property
    def x_is_ordered(self) -> bool:
        """Whether x has a meaningful order, so a trend can be described."""
        return self.x_type in {"temporal", "ordinal", "quantitative"}

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.spec, indent=indent)


def _looks_like_year(name: str, values: Sequence[Any]) -> bool:
    if "year" not in name.lower():
        return False
    nums = [v for v in values if isinstance(v, (int, float))]
    return bool(nums) and all(1900 <= float(v) <= 2200 for v in nums)


def profile_columns(rows: Sequence[dict[str, Any]]) -> list[ColumnInfo]:
    """Classify result columns into Vega-Lite types from the data itself."""
    if not rows:
        return []
    out: list[ColumnInfo] = []
    for name in rows[0]:
        values = [r.get(name) for r in rows if r.get(name) is not None]
        numeric = bool(values) and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                       for v in values)
        n_unique = len({str(v) for v in values})

        if _looks_like_year(name, values):
            # A year is numeric but belongs on an ordinal axis: quantitative
            # would render 2017-2024 with fractional gridlines like 2017.5.
            vega_type = "ordinal"
        elif numeric:
            vega_type = "quantitative"
        elif values and all(_is_date(v) for v in values):
            vega_type = "temporal"
        else:
            vega_type = "nominal"
        longest = max((len(str(v)) for v in values), default=0)
        out.append(ColumnInfo(name, vega_type, n_unique, numeric, longest))
    return out


#: Columns whose names say they are categories. A long company name is still a
#: company name, and a section heading is still a heading.
_REAL_LABELS = frozenset({"ticker", "company", "name", "metric", "section", "unit"})


def _looks_like_prose(col: ColumnInfo, n_rows: int) -> bool:
    """Whether this column is text rather than a category.

    A category is short and repeats. One long distinct value per row is a
    sentence, or a value pasted into a string, and an axis made of those is
    not a chart. The case that forced this: a query built
    ``CONCAT('Net Income:', CAST(value AS TEXT)) AS description``, every row
    distinct, and the result was five bars labelled with their own values.
    """
    if col.name in _REAL_LABELS:
        return False
    if col.max_len > 32:
        return True
    return n_rows > 2 and col.n_unique == n_rows and col.max_len > 12


def _is_date(value: Any) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)))


SYSTEM_PROMPT = """\
You choose how to present a query result as a chart.

Reply with JSON only, exactly these keys:
{"mark": "line|bar|point|area", "title": "a short title"}

Guidance:
- line  : one series over time (fiscal years ascending)
- bar   : comparison across categories, rankings, one value per company
- point : relationship between two numeric quantities
- area  : cumulative magnitude over time

The title should name what is shown, under 60 characters, no trailing period."""


def ask_for_mark(
    backend,
    question: str,
    columns: Sequence[ColumnInfo],
    rows: Sequence[dict[str, Any]],
    max_preview_rows: int = 5,
) -> tuple[str | None, str | None]:
    """Ask the model for a mark and title. Returns ``(mark, title)``, either None.

    Failures are swallowed deliberately: an unparseable reply falls back to the
    deterministic choice rather than breaking the chart. The caller records that
    the fallback was used.
    """
    preview = [
        {c.name: r.get(c.name) for c in columns} for r in rows[:max_preview_rows]
    ]
    user = (
        f"Question: {question}\n\n"
        f"Result columns: "
        f"{', '.join(f'{c.name} ({c.vega_type})' for c in columns)}\n"
        f"Row count: {len(rows)}\n"
        f"First rows: {json.dumps(preview, default=str)}"
    )
    try:
        raw = backend.generate(SYSTEM_PROMPT, user, max_new_tokens=120)
    except Exception:
        return None, None

    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        found = next((m for m in MARKS if m in raw.lower()), None)
        return found, None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, None
    mark = str(parsed.get("mark", "")).lower().strip()
    title = parsed.get("title")
    return (mark if mark in MARKS else None), (str(title) if title else None)


#: x-axis types each mark can honestly represent.
#:   line/area imply an order along x, so a nominal x is meaningless
#:   point implies two measured quantities
#:   bar works for anything
_MARK_REQUIREMENTS: dict[str, frozenset[str]] = {
    "line": frozenset({"temporal", "ordinal", "quantitative"}),
    "area": frozenset({"temporal", "ordinal", "quantitative"}),
    "point": frozenset({"quantitative", "temporal"}),
    "bar": frozenset({"nominal", "ordinal", "temporal", "quantitative"}),
}


def mark_is_compatible(mark: str, x: ColumnInfo | None, n_rows: int) -> bool:
    """Whether a mark can honestly represent data with this x axis.

    ``fiscal_year`` is classified ordinal, and an ordinal x *is* ordered, so a
    line over fiscal years is fine. A line over tickers is not.
    """
    if mark not in _MARK_REQUIREMENTS:
        return False
    if mark in {"line", "area"} and n_rows < 2:
        return False
    if x is None:
        return mark == "bar"
    return x.vega_type in _MARK_REQUIREMENTS[mark]


def choose_encodings(columns: Sequence[ColumnInfo], n_rows: int) -> dict[str, Any]:
    """Pick x, y and colour from the result shape. Deterministic.

    Preference order for x is time, then the lowest-cardinality label; y is the
    numeric measure. This is the part that must never reference a column that is
    not in the result, which is the failure mode of model-generated specs.
    """
    by_name = {c.name: c for c in columns}
    numeric = [c for c in columns if c.vega_type == "quantitative"]
    temporal = [c for c in columns if c.vega_type == "temporal"]
    ordinal = [c for c in columns if c.vega_type == "ordinal"]
    nominal = [c for c in columns if c.vega_type == "nominal"]

    # y: prefer a column literally called value, else the first numeric one.
    y = next((c for c in numeric if c.name == "value"), numeric[0] if numeric else None)

    # x: fiscal_year beats any other ordinal; then temporal; then the label with
    # the fewest distinct values that is not y.
    #
    # Every candidate must vary. A constant column as x stacks every mark on one
    # position, and this bites hardest exactly where it is least obvious: a
    # cross-company ranking for a single year has a `fiscal_year` column, so the
    # preferred-column shortcut would pick it and collapse three companies into
    # one bar. The `n_unique > 1` test below is therefore applied to the
    # preferred names too, not just to the fallback labels.
    # With a single row there is only one mark, so a "constant" column is not
    # really constant -- it is the label for that one value, and dropping it
    # leaves an unlabelled bar. The variation requirement therefore applies only
    # when there is more than one row to spread along the axis.
    def varies(col: ColumnInfo | None) -> bool:
        if col is None or col is y:
            return False
        return col.n_unique > 1 or n_rows <= 1

    x = None
    for candidate in ("fiscal_year", "period_end"):
        col = by_name.get(candidate)
        if varies(col):
            x = col
            break
    if x is None:
        x = next((c for c in temporal if varies(c)), None)
    if x is None:
        x = next((c for c in ordinal if varies(c)), None)
    if x is None:
        # A constant column is the worst possible x axis: every mark lands on one
        # position and the chart reads as a single bar. `unit` is the usual
        # culprit, since a well-formed result set has exactly one unit. So
        # single-valued columns are excluded outright, and among the rest the
        # recognised entity columns win before cardinality is considered.
        #
        # Free text is excluded as well. A label is a category, which means a
        # short value that repeats; a column holding one long distinct string
        # per row is a sentence, and putting it on an axis produces the chart
        # that reported Intel's net income against "Net Income:19868000000".
        # Nothing downstream recovers from that: the chart is unreadable and
        # the narration, left with no year column, invented two.
        labels = [
            c for c in nominal
            if c is not y and (c.n_unique > 1 or n_rows <= 1)
            and not _looks_like_prose(c, n_rows)
        ]
        preferred = ("ticker", "company", "name", "metric", "section")
        x = next(
            (c for key in preferred for c in labels if c.name == key),
            min(labels, key=lambda c: c.n_unique) if labels else None,
        )
    if x is None and len(numeric) >= 2:
        x = next(c for c in numeric if c is not y)

    # colour: a second low-cardinality label, for multi-series charts.
    color = None
    candidates = [
        c for c in list(nominal) + list(ordinal)
        if c is not x and c is not y and 1 < c.n_unique <= 12
        # Only worth a colour channel if it actually splits the data into
        # series; otherwise it adds a legend that explains nothing.
        and c.n_unique < n_rows
    ]
    if candidates:
        color = min(candidates, key=lambda c: c.n_unique)

    return {"x": x, "y": y, "color": color}


def build_chart_spec(
    rows: Sequence[dict[str, Any]],
    question: str = "",
    backend=None,
    title: str | None = None,
    mark: str | None = None,
) -> ChartSpec:
    """Build a valid Vega-Lite spec for a result set."""
    warnings: list[str] = []
    rows = [dict(r) for r in rows]

    if not rows:
        return ChartSpec(
            spec={
                "$schema": VEGA_SCHEMA,
                "description": "no data",
                "data": {"values": []},
                "mark": "text",
                "encoding": {},
                "title": title or "No matching data",
            },
            mark="text", x=None, y=None, color=None,
            reason="query returned no rows",
            warnings=["the query returned no rows; nothing to chart"],
        )

    # A result carrying more than one unit is not one chart. Dollars, share
    # counts and per-share amounts share no axis, and plotting them together
    # does not look wrong: it looks like a chart. "Show revenue for Apple,
    # Microsoft and NVIDIA in 2025" returned every metric for all three
    # companies and drew bars reading 2.6 trillion, stacking USD, shares and
    # USD/shares on one scale. Refusing is the only honest option, because
    # there is no rescaling that makes those comparable.
    units = {str(r.get("unit")) for r in rows if r.get("unit") not in (None, "")}
    if len(units) > 1:
        listed = ", ".join(sorted(units))
        return ChartSpec(
            spec={
                "$schema": VEGA_SCHEMA,
                "data": {"values": rows},
                "mark": "text",
                "encoding": {},
                "title": title or "Mixed units: not chartable",
            },
            mark="text", x=None, y=None, color=None,
            reason=f"rows carry more than one unit ({listed})",
            warnings=[
                f"the result mixes {len(units)} units ({listed}), which cannot "
                f"share an axis; filter to one metric and ask again"
            ],
        )

    columns = profile_columns(rows)
    picked = choose_encodings(columns, len(rows))
    x, y, color = picked["x"], picked["y"], picked["color"]

    if y is None:
        return ChartSpec(
            spec={
                "$schema": VEGA_SCHEMA,
                "data": {"values": rows},
                "mark": "text",
                "encoding": {},
                "title": title or "Result has no numeric column",
            },
            mark="text", x=None, y=None, color=None,
            reason="no numeric column to plot",
            warnings=["no numeric column in the result; rendering as a table instead"],
        )

    # Deterministic default, then let the model override the mark only.
    if x is not None and x.name in {"fiscal_year", "period_end"} and len(rows) > 1:
        default_mark, reason = "line", "time series over fiscal years"
    elif x is not None and x.vega_type in {"nominal", "ordinal"}:
        default_mark, reason = "bar", "comparison across categories"
    elif x is not None and x.vega_type == "quantitative":
        default_mark, reason = "point", "two numeric quantities"
    else:
        default_mark, reason = "bar", "single measure"

    chosen = mark
    if chosen is None and backend is not None:
        suggested, suggested_title = ask_for_mark(backend, question, columns, rows)
        if suggested:
            # The model owns taste among valid options; it does not get to pick
            # an invalid one. A line across nominal categories draws a trend
            # between unrelated companies, which is not a styling preference but
            # a false claim about the data, so an incompatible suggestion is
            # dropped rather than honoured.
            if mark_is_compatible(suggested, x, len(rows)):
                chosen = suggested
                reason = f"{reason}; model suggested {suggested}"
            else:
                warnings.append(
                    f"model suggested {suggested!r}, which the data shape does not "
                    f"support (x is {x.vega_type if x else 'absent'}); used "
                    f"{default_mark!r} instead"
                )
        else:
            warnings.append("model did not return a usable mark; used the default")
        if title is None and suggested_title:
            title = suggested_title
    if chosen is None:
        chosen = default_mark

    # A single row cannot be a line.
    if chosen in {"line", "area"} and len(rows) < 2:
        chosen = "bar"
        warnings.append("only one row; a line chart needs at least two points")

    # Several rows sharing an x position, with nothing to tell them apart.
    # Vega-Lite STACKS a bar chart in that case, silently, and the result is a
    # column whose height is a sum the data never contained: ten rows of Apple
    # revenue and net income became two bars reaching 2.0T, a figure Apple has
    # never reported and which no check downstream could question, because the
    # addition happened in the renderer. Points do not stack, so the overlap
    # stays visible, and the warning says what is on screen.
    # A line is as wrong as a bar here, and less obviously so. Ten Apple rows
    # of revenue and net income sharing five years drew one line zigzagging
    # between the two metrics, which looks like a volatile series rather than
    # like two series on top of each other. Points stack nothing and join
    # nothing, so what is on screen is what came back.
    if x is not None and color is None and x.n_unique < len(rows):
        per_position = len(rows) / max(x.n_unique, 1)
        if chosen in {"bar", "area", "line"}:
            chosen = "point"
        warnings.append(
            f"{len(rows)} rows share {x.n_unique} {x.name} values, about "
            f"{per_position:.0f} per position, and no column distinguishes "
            f"them. Shown as separate points: they are neither summed nor "
            f"joined into a series."
        )

    encoding: dict[str, Any] = {
        "y": {
            "field": y.name,
            "type": "quantitative",
            "title": _pretty(y.name),
            "axis": {"format": "~s"},
        }
    }
    if x is not None:
        encoding["x"] = {
            "field": x.name,
            "type": x.vega_type,
            "title": _pretty(x.name),
        }
        if chosen == "bar" and x.vega_type in {"nominal", "ordinal"} and x.n_unique > 6:
            encoding["x"]["axis"] = {"labelAngle": -45}
    if color is not None:
        encoding["color"] = {
            "field": color.name,
            "type": color.vega_type,
            "title": _pretty(color.name),
        }

    tooltip = [
        {"field": c.name, "type": c.vega_type, "title": _pretty(c.name)}
        for c in columns
    ]
    encoding["tooltip"] = tooltip

    spec: dict[str, Any] = {
        "$schema": VEGA_SCHEMA,
        "title": title or _default_title(question, y, x),
        "data": {"values": rows},
        "mark": {"type": chosen, "tooltip": True, "point": chosen == "line"},
        "encoding": encoding,
        "width": "container",
        "height": 320,
        "autosize": {"type": "fit", "contains": "padding"},
    }

    return ChartSpec(
        spec=spec, mark=chosen,
        x=x.name if x else None, y=y.name,
        color=color.name if color else None,
        reason=reason, warnings=warnings,
        x_type=x.vega_type if x else None,
    )


def _pretty(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


def _default_title(question: str, y: ColumnInfo, x: ColumnInfo | None) -> str:
    if question:
        trimmed = question.strip().rstrip("?").strip()
        if len(trimmed) <= 70:
            return trimmed
    if x is not None:
        return f"{_pretty(y.name)} by {_pretty(x.name)}"
    return _pretty(y.name)


def validate_spec(spec: dict[str, Any]) -> list[str]:
    """Structural check that encodings reference real columns.

    Not a full Vega-Lite schema validation; it catches the one error class that
    actually occurs, which is an encoding pointing at a field the data does not
    contain. That renders as a blank chart with no error in the console.
    """
    problems: list[str] = []
    if spec.get("$schema") != VEGA_SCHEMA:
        problems.append("missing or wrong $schema")
    values = (spec.get("data") or {}).get("values")
    if values is None:
        problems.append("spec has no data.values")
        return problems
    if not values:
        return problems
    available = set(values[0])
    for channel, definition in (spec.get("encoding") or {}).items():
        defs = definition if isinstance(definition, list) else [definition]
        for d in defs:
            field_name = d.get("field") if isinstance(d, dict) else None
            if field_name and field_name not in available:
                problems.append(
                    f"encoding {channel!r} references {field_name!r}, which is not "
                    f"in the data (have: {sorted(available)})"
                )
    return problems

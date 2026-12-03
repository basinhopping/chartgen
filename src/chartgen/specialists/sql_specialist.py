"""The SQL specialist: question in, rows out.

Four steps, each of which can fail in a way the caller needs to distinguish:

    generate -> validate -> execute -> return rows

Failure handling is the interesting part. A generated query can be rejected by
the validator, or accepted and then rejected by PostgreSQL. Both are recoverable
by showing the model its own error and asking again, which is worth exactly one
retry: the second attempt fixes most syntax and column-name mistakes, and
attempts beyond that mostly reword the same misunderstanding while costing a full
generation each. So ``max_attempts`` defaults to 2, and every attempt is recorded
in the trace rather than only the one that worked -- a demo that silently retried
is a demo whose latency numbers are wrong.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

from chartgen.db.safe_sql import UnsafeSQL, ValidationResult, validate_sql
from chartgen.db.schema_card import SchemaCard, static_card

# ---------------------------------------------------------------------------
# schema semantics
#
# ``validate_sql`` answers "is this safe to run". These answer "does this mean
# anything", which is a different question and the one that was missing. Both
# checks below were written after a query that was perfectly safe, ran without
# error, and produced a confident chart of nonsense.
# ---------------------------------------------------------------------------

#: Relations whose rows are only comparable within a single metric. A query
#: against one of these with no metric predicate returns every metric at once.
#: "Show revenue for Apple, Microsoft and NVIDIA in 2025" did exactly that: 53
#: rows for a three-row question, which the chart layer then stacked into bars
#: reading 2.6 trillion, mixing dollars, share counts and per-share amounts on
#: one axis. Nothing failed. The answer was simply meaningless.
METRIC_KEYED_RELATIONS: tuple[str, ...] = (
    "v_annual_metrics", "v_facts_latest", "facts",
)

#: ``metric`` as a column being compared, rather than the word appearing inside
#: a relation name. ``\b`` treats ``_`` as a word character, so this does not
#: match inside ``v_annual_metrics`` or ``metrics_available``.
_METRIC_PREDICATE_RE = re.compile(
    r"\bmetric\b\s*(?:=|!=|<>|\bin\b|\blike\b|\bilike\b)", re.IGNORECASE)

#: The string literals being compared against ``metric``, so an unmapped name
#: can be caught before the query runs and returns a confident empty set.
#:
#: Two patterns rather than one, and narrowly anchored. A single pattern that
#: scanned to the end of the line captured every literal after the metric as
#: well: on `WHERE metric = 'total_assets' AND ticker = 'MSFT'` it read MSFT as
#: a metric name and refused the query with "the corpus has no metric named
#: 'MSFT'". Since nearly every real query has predicates after the metric, that
#: would have rejected almost everything.
_METRIC_EQ_RE = re.compile(
    r"\bmetric\b\s*(?:=|!=|<>)\s*'([^']*)'", re.IGNORECASE)
_METRIC_IN_RE = re.compile(
    r"\bmetric\b\s*\bin\b\s*\(([^)]*)\)", re.IGNORECASE)
_QUOTED_RE = re.compile(r"'([^']*)'")


#: ``metric`` as a standalone token, so a query that projects or groups by it
#: can be told apart from one that never mentions it.
_METRIC_WORD_RE = re.compile(r"\bmetric\b", re.IGNORECASE)


def missing_metric_filter(sql: str) -> str | None:
    """Explain why this query is not interpretable, or None if it is.

    The requirement is weaker than "must filter on metric", deliberately.
    ``SELECT DISTINCT metric FROM v_annual_metrics WHERE ticker = 'AAPL'`` is a
    perfectly good question about what is available, and demanding a predicate
    would reject it. What actually breaks is a query that neither filters on
    metric nor returns it, because then the rows carry values from several
    metrics with nothing to tell them apart. That is the shape that produced 53
    rows for a three-row question and a chart reading 2.6 trillion.

    So: filter on it, or select it. Either makes the result mean something.
    """
    lowered = sql.lower()
    if not any(rel in lowered for rel in METRIC_KEYED_RELATIONS):
        return None
    if _METRIC_PREDICATE_RE.search(sql):
        return None
    # SELECT * brings the metric column with it.
    head = lowered.split(" from ", 1)[0]
    if "*" in head:
        return None
    if _METRIC_WORD_RE.search(sql):
        return None
    return (
        "this query reads a metric-keyed relation without filtering on "
        "`metric` or returning it, so the rows mix several metrics with no way "
        "to tell them apart. Either add a predicate such as "
        "metric = 'revenue', or include the metric column in the SELECT."
    )


def _literals_for_column(sql: str, column: str) -> list[str]:
    """String literals this query compares a named column against.

    Anchored narrowly on purpose: a pattern that scans to the end of the line
    captures every later literal too, which once made `WHERE metric =
    'total_assets' AND ticker = 'MSFT'` report MSFT as a metric name.
    """
    eq = re.compile(rf"\b{re.escape(column)}\b\s*(?:=|!=|<>)\s*'([^']*)'",
                    re.IGNORECASE)
    inlist = re.compile(rf"\b{re.escape(column)}\b\s*\bin\b\s*\(([^)]*)\)",
                        re.IGNORECASE)
    found: list[str] = []

    def take(name: str) -> None:
        name = name.strip()
        if name and name not in found:
            found.append(name)

    for match in eq.finditer(sql):
        take(match.group(1))
    for match in inlist.finditer(sql):
        for literal in _QUOTED_RE.findall(match.group(1)):
            take(literal)
    return found


def metrics_referenced(sql: str) -> list[str]:
    """Metric names the query compares against, in order of appearance."""
    return _literals_for_column(sql, "metric")


def tickers_referenced(sql: str) -> list[str]:
    """Ticker symbols the query compares against."""
    return _literals_for_column(sql, "ticker")


def suggest_metric(bad: str, allowed: Sequence[str]) -> str | None:
    """The real metric this one was probably meant to be, or None.

    Asked about Netflix's stock based compensation the model wrote
    ``metric = 'stockbasedcompensation'``. The corpus holds
    ``stock_based_compensation`` with a real value of 368,449,000. The guard
    refused it correctly and then said nothing useful, because metrics had no
    near-miss handling while tickers did.

    Separators are stripped before comparing, so punctuation differences match
    exactly rather than approximately: ``stockbasedcompensation``,
    ``stock-based-compensation`` and ``Stock Based Compensation`` are all the
    same name written differently, and none of them is a guess.
    """
    import difflib

    if not bad or not allowed:
        return None

    def squash(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    target = squash(bad)
    for metric in allowed:
        if squash(metric) == target:
            return metric
    close = difflib.get_close_matches(
        target, [squash(m) for m in allowed], n=1, cutoff=0.82)
    if close:
        for metric in allowed:
            if squash(metric) == close[0]:
                return metric
    return None


def suggest_ticker_from_question(
    question: str, companies: Sequence[tuple[str, str]]
) -> str | None:
    """A ticker found by matching the company's NAME in the question.

    The case edit distance cannot reach: asked about Broadcom the model wrote
    ``BRCM``, which is Broadcom's pre-2018 ticker and nowhere near ``AVGO``.
    The question says "Broadcom" though, and the schema card knows Broadcom is
    AVGO, so the answer is in hand without guessing.
    """
    if not question or not companies:
        return None
    lowered = question.lower()
    best: tuple[int, str] | None = None
    for ticker, name in companies:
        if not name:
            continue
        # Longest first, so "Advanced Micro Devices" is not beaten by a
        # shorter name that also appears.
        for candidate in (name, name.split(",")[0], name.split()[0]):
            key = candidate.strip().lower()
            if len(key) < 3:
                continue
            if re.search(rf"\b{re.escape(key)}\b", lowered):
                if best is None or len(key) > best[0]:
                    best = (len(key), ticker)
    return best[1] if best else None


#: Wordings that ask for a value per year rather than one value.
_SERIES_RE = re.compile(
    r"\bover time\b|\bby (?:fiscal )?year\b|\beach year\b|\bevery year\b|"
    r"\bper year\b|\bover the years\b|\btrend\b|\btrajectory\b|\bhistory\b|"
    r"\bfrom \d{4} to \d{4}\b|\bbetween \d{4} and \d{4}\b|\bsince \d{4}\b|"
    r"\bover the (?:last|past) \w+ years\b|\bhow (?:has|did|have)\b.*\bchang",
    re.IGNORECASE,
)

#: Aggregation makes adding a bare column to the projection invalid, so the
#: time-column repair stands down and the query goes round the retry instead.
_AGGREGATE_RE = re.compile(
    r"\bgroup\s+by\b|\b(?:sum|avg|count|min|max|stddev|variance)\s*\(",
    re.IGNORECASE)


def wants_a_series(question: str) -> bool:
    """Does this question ask for a value per year?"""
    return bool(_SERIES_RE.search(question or ""))


def metric_in_question(question: str, allowed: Sequence[str]) -> str | None:
    """The one metric this question names, or None if zero or several.

    Matched longest first, so "cost of revenue" is not read as "revenue".
    Returns None when the question names more than one, because then guessing
    which was meant is exactly the kind of invention this file exists to stop.
    """
    if not question or not allowed:
        return None
    lowered = re.sub(r"[^a-z0-9 ]+", " ", question.lower())
    lowered = re.sub(r"\s+", " ", lowered)
    hits: list[str] = []
    for metric in sorted(allowed, key=len, reverse=True):
        phrases = [metric.replace("_", " ").lower()]
        phrases.extend(_METRIC_ALIASES.get(metric, ()))
        for phrase in phrases:
            if re.search(rf"\b{re.escape(phrase)}\b", lowered):
                if not any(phrase in h.replace("_", " ") for h in hits):
                    hits.append(metric)
                break
    return hits[0] if len(hits) == 1 else None


#: How people write these metrics when they are not reading the column list.
#: Matched the same way as the column name itself, longest metric first, so an
#: alias cannot steal a question that names its metric outright.
_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "research_and_development": ("r d", "r d spending", "r d spend", "rd spending"),
    "capital_expenditure": ("capex", "capital spending", "capital spend"),
    "selling_general_administrative": ("sg a", "sga", "overhead"),
    "cost_of_revenue": ("cogs", "cost of sales", "cost of goods sold"),
    "earnings_per_share": ("eps",),
    "operating_cash_flow": ("cash from operations", "cash flow from operations"),
    "stock_based_compensation": ("sbc", "stock comp", "share based compensation"),
    "shares_outstanding": ("share count",),
    "cash_and_equivalents": ("cash on hand", "cash position"),
    "stockholders_equity": ("shareholders equity", "book value of equity"),
}


def inject_metric_predicate(sql: str, metric: str) -> str | None:
    """Add ``metric = '<metric>'`` to a query that forgot it.

    Only on a plain single-SELECT query. A CTE has several WHERE clauses and
    no way to tell from a regex which one governs the output, and putting the
    predicate in the wrong one changes the answer silently, which is worse
    than refusing.
    """
    if re.search(r"\bwith\b\s+\w+\s+as\s*\(", sql, re.IGNORECASE):
        return None
    if len(re.findall(r"\bfrom\b", sql, re.IGNORECASE)) != 1:
        return None

    where = re.search(r"\bwhere\b", sql, re.IGNORECASE)
    if where:
        at = where.end()
        return sql[:at] + f" metric = '{metric}' AND" + sql[at:]

    tail = re.search(r"\b(order\s+by|group\s+by|limit)\b", sql, re.IGNORECASE)
    at = tail.start() if tail else len(sql.rstrip().rstrip(";"))
    return sql[:at] + f" WHERE metric = '{metric}' " + sql[at:]


def inject_time_column(sql: str, column: str = "fiscal_year") -> str | None:
    """Add the year to the projection of a series query that omitted it.

    Asked to compare net income for two companies OVER TIME, the model wrote
    ``SELECT ticker, metric, value, unit`` with no year at all. Nine rows came
    back, the chart had nothing to put on the x axis but ticker, and nine
    values collapsed onto two bars that looked like totals. The query was
    valid, safe and unable to answer the question.

    Adding a column to the projection cannot change which rows are returned,
    so this is safe where there is no aggregation. Where there is, it would
    change the grouping, and the query is retried instead.
    """
    if _AGGREGATE_RE.search(sql):
        return None
    # A CTE has more than one projection and this patches the first one it
    # finds, which is the inner SELECT. The year would land inside the CTE and
    # the outer query would still come back without it, so the repair would
    # report success having changed nothing that matters. Same reasoning as
    # the metric-predicate repair, which has stood down on CTEs from the
    # start; this one was missing the guard.
    if re.search(r"\bwith\b\s+\w+\s+as\s*\(", sql, re.IGNORECASE):
        return None
    if re.search(rf"\b{re.escape(column)}\b", sql.split(" from ", 1)[0]
                 if " from " in sql.lower() else sql, re.IGNORECASE):
        return None
    if not re.search(rf"\b{re.escape(column)}\b", sql, re.IGNORECASE):
        # The column is not mentioned anywhere, including the WHERE clause, so
        # the relation may not even have it. Do not invent a column name.
        if "v_annual_metrics" not in sql.lower():
            return None
    match = re.search(r"\bselect\b(\s+distinct\b)?", sql, re.IGNORECASE)
    if not match:
        return None
    at = match.end()
    return sql[:at] + f" {column}," + sql[at:]


#: Text being BUILT rather than selected: a CASE arm returning a quoted
#: string, a CONCAT call, or the || operator. A filter never needs any of
#: these, so there is no legitimate use of them in a query against this schema.
_TEXT_BUILDING_RE = (
    (re.compile(r"\b(?:then|else)\s+'", re.IGNORECASE), "a CASE arm returning text"),
    (re.compile(r"\bconcat\s*\(", re.IGNORECASE), "CONCAT()"),
    (re.compile(r"\|\|"), "the || operator"),
)


#: Years the query filters on. Covers = and BETWEEN, which is every form the
#: model writes for a year predicate against this schema.
_YEAR_PREDICATE_RE = re.compile(
    r"\bfiscal_year\b\s*(?:=\s*(\d{4})"
    r"|between\s+(\d{4})\s+and\s+(\d{4})"
    r"|in\s*\(([^)]*)\))",
    re.IGNORECASE,
)


def years_outside_coverage(
    sql: str, year_range: tuple[int, int] | None
) -> list[int]:
    """Years the query asks for that the corpus does not hold.

    Not an error, and the query runs happily: it returns nothing. The empty
    result then got the generic message about segment breakdowns and ratios,
    which is true and has nothing to do with why this particular question came
    back empty. Asked for Apple's revenue in 2015 a reader deserves to be told
    the corpus starts later, not handed a paragraph about ratios.
    """
    if not year_range:
        return []
    low, high = year_range
    asked: list[int] = []
    for match in _YEAR_PREDICATE_RE.finditer(sql):
        single, lo, hi, listed = match.groups()
        if single:
            asked.append(int(single))
        elif lo and hi:
            asked.extend((int(lo), int(hi)))
        elif listed:
            asked.extend(int(v) for v in re.findall(r"\d{4}", listed))
    return sorted({y for y in asked if y < low or y > high})


#: Where the prose half of a hybrid question starts. Each alternative is a
#: connector; the tail after it still has to look like a request for prose
#: before anything is cut, so "Compare revenue and net income" keeps its tail.
_PROSE_HALF_RE = re.compile(
    r"(?:,\s*)?\s+(?:and\s+)?(?:"
    r"line[sd]?\s+up\s+with"
    r"|explain(?:s|ed)?\b"
    r"|(?:what|how|why)\s+(?:do|does|did|is|are|the|they|management|it)\b"
    r"|what\s+(?:they|management)\b"
    r"|how\s+(?:does|do|did)\b"
    r"|why\b"
    r")",
    re.IGNORECASE,
)

#: Words that mark the tail as a request for the filing's words rather than
#: more figures.
_PROSE_WORDS_RE = re.compile(
    r"\b(say|says|said|saying|explain|explains|explained|attribut\w*|credit\w*"
    r"|describ\w*|discuss\w*|mention\w*|management|filing|commentary|narrative"
    r"|reason\w*|driver\w*|drove|cause\w*)\b",
    re.IGNORECASE,
)


def numeric_half(question: str) -> str:
    """The part of a hybrid question that SQL can answer.

    A hybrid question carries two halves and the whole thing was reaching the
    SQL prompt. Asked to "show Meta's revenue trend and what management
    attributes it to", a text-to-SQL model does what it is told: it tries to
    answer both, and the only way to put an attribution in a result set is to
    write one.

        CASE WHEN metric = 'revenue' THEN 'Revenue grew' ... END AS commentary
        CONCAT('Net Income:', CAST(value AS TEXT)) AS description
        description AS filing_comment

    Refusing those and retrying does not help, because the retry gets the same
    question and makes the same reading of it. The question has to stop asking.

    So the prose half is cut before the prompt is built, deterministically,
    and only when the tail after the connector actually reads as a request for
    prose. "Compare revenue and net income for Apple" has a connector and no
    prose words after it, so it survives whole.
    """
    if not question:
        return question
    for match in _PROSE_HALF_RE.finditer(question):
        head, tail = question[: match.start()], question[match.start():]
        if not _PROSE_WORDS_RE.search(tail):
            continue
        head = head.strip().rstrip(",;")
        # The connector can take its preposition with it. "compare with what
        # management says" cuts to "...revenue trend compare with", which is
        # a sentence waiting for its other half.
        words = head.split()
        while words and words[-1].lower() in _DANGLING_WORDS:
            words.pop()
        head = " ".join(words)
        # A cut that leaves nothing to query is not a cut worth making.
        if len(words) >= 3:
            return head
    return question


#: Words that cannot end a question, because each one introduces whatever was
#: on the other side of the cut.
_DANGLING_WORDS = frozenset({
    "with", "to", "against", "and", "or", "versus", "vs", "for", "about",
    "by", "from", "than", "as", "of", "in", "on", "at", "the", "a",
})


#: Columns that identify what a row is ABOUT. Two rows agreeing on all of
#: these and carrying no period are two readings of the same thing with no way
#: to tell which is which.
_IDENTITY_COLUMNS = ("ticker", "company", "cik", "metric", "section")
_TIME_COLUMNS = ("fiscal_year", "period_end", "year", "fy")


def _is_measure(name: str, values: Sequence[Any]) -> bool:
    """Whether a column holds the figure rather than says which figure it is."""
    nums = [v for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(nums) != len(values) or not nums:
        return False
    if "year" in name.lower():
        return False
    # A column of four-digit integers in a plausible year range is a period,
    # not a measure, whatever it is called.
    return not all(isinstance(v, int) and 1800 <= v <= 2199 for v in nums)


def result_lacks_time(rows: Sequence[dict[str, Any]]) -> str | None:
    """Refuse a result whose rows cannot be told apart.

    Checked on the data rather than guessed from the wording, because the
    wording test kept missing it. "How has Intel's net income moved" does not
    say "over time" and "Compare revenue and net income for Apple" does not
    either.

    The test is simple once stated: group the rows by everything that is not a
    figure. If two rows land in the same group, the result says the same thing
    twice with two different numbers, and nothing downstream can choose
    between them. Both failures were this, in different disguises.

    Intel returned five net income rows with no year on any of them, so the
    chart had no time column and used a computed change percentage as the x
    axis, and the narration, with no periods to name, named 1986, 2011 and
    2008. Apple returned ten rows of two metrics: first with no year, which
    stacked five years of revenue into one 2.0T bar, and then with the year
    but without the metric column, which drew revenue and net income as a
    single zigzagging line and reported Apple's revenue "rising from $99.8
    billion in 2022", a net income figure, "to $478.8 billion in 2026".

    Neither query failed, and every row in both was real. The missing piece
    was never a value. It was the column that says which thing each row is.
    """
    if len(rows) < 2:
        return None
    columns = list(rows[0])
    by_column = {c: [r.get(c) for r in rows] for c in columns}
    keys = [c for c in columns if not _is_measure(c, by_column[c])]
    if not keys:
        return None
    seen: dict[tuple[Any, ...], int] = {}
    for row in rows:
        key = tuple(row.get(c) for c in keys)
        seen[key] = seen.get(key, 0) + 1
    worst = max(seen.values())
    if worst < 2:
        # One row per thing. A ranking across companies for a single year
        # looks like this and is perfectly answerable.
        return None
    shared = [c for c in keys if len(set(map(str, by_column[c]))) > 1] or keys
    wanted = [c for c in ("fiscal_year", "metric") if c not in columns]
    advice = (f"Add {_and_list(wanted)} to the SELECT." if wanted else
              "Return one row per thing being measured.")
    return (
        f"the result has {worst} rows with the same {_and_list(shared)} and "
        f"nothing to tell them apart, so neither the chart nor the summary "
        f"can say which is which. {advice}"
    )


def _and_list(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def metrics_in_question(question: str, allowed: Sequence[str]) -> list[str]:
    """Every metric the question names, longest first so no name shadows another."""
    if not question or not allowed:
        return []
    lowered = re.sub(r"[^a-z0-9 ]+", " ", question.lower())
    lowered = re.sub(r"\s+", " ", lowered)
    hits: list[str] = []
    for metric in sorted(allowed, key=len, reverse=True):
        phrases = [metric.replace("_", " ").lower()]
        phrases.extend(_METRIC_ALIASES.get(metric, ()))
        for phrase in phrases:
            if re.search(rf"\b{re.escape(phrase)}\b", lowered):
                if not any(phrase in h.replace("_", " ") for h in hits):
                    hits.append(metric)
                break
    return hits


def tickers_in_question(
    question: str, companies: Sequence[tuple[str, str]]
) -> list[str]:
    """Every company the question names, by ticker or by name."""
    if not question:
        return []
    lowered = question.lower()
    found: list[str] = []
    for ticker, name in companies:
        keys = [ticker.lower()]
        if name:
            keys.extend(k.strip().lower() for k in
                        (name, name.split(",")[0], name.split()[0]))
        if any(len(k) >= 2 and re.search(rf"\b{re.escape(k)}\b", lowered)
               for k in keys):
            found.append(ticker)
    return found


def fallback_query(
    question: str,
    metrics: Sequence[str],
    companies: Sequence[tuple[str, str]],
    row_limit: int = 500,
) -> str | None:
    """The query to run when the generated ones all failed.

    Written here, in Python, from the question's own nouns. It is only
    attempted when the question names one metric and at least one company,
    which is the shape most of these questions have, and it is the query the
    model was trying to write before it reached for commentary.

    This is a floor, not a feature. A specialist that cannot produce a working
    query after every attempt should still answer a question whose answer is
    one obvious SELECT, rather than handing the reader a parser error.
    """
    named = metrics_in_question(question, metrics)
    tickers = sorted(set(tickers_in_question(question, companies)))
    if not named or not tickers:
        return None
    quoted = ", ".join(f"'{t}'" for t in tickers)
    where = f"ticker IN ({quoted})" if len(tickers) > 1 else f"ticker = {quoted}"
    if len(named) > 1:
        metric_clause = "metric IN ({})".format(
            ", ".join(f"'{m}'" for m in sorted(named)))
    else:
        metric_clause = f"metric = '{named[0]}'"
    return (
        "SELECT ticker, fiscal_year, metric, value, unit FROM v_annual_metrics "
        f"WHERE {where} AND {metric_clause} "
        f"ORDER BY ticker, metric, fiscal_year LIMIT {row_limit}"
    )


_SUPERLATIVE_RE = re.compile(
    r"\b(?:which|what)\s+compan(?:y|ies)\b|\b(?:the\s+)?"
    r"(?:most|highest|largest|biggest|lowest|smallest|top|best|worst)\b",
    re.IGNORECASE,
)


def ranking_without_a_year(question: str, sql: str) -> str | None:
    """Refuse a cross-company comparison that spans every year at once.

    "Which company has the most cash on hand?" names no year, and the query
    came back without a year predicate: 62 rows, sixteen companies times
    however many years each has. The chart drew overlapping bars on one
    position per ticker and the ranking compared a company's 2021 against
    another's 2026.

    Only fires when the question itself names no year, because a question that
    does name one and still omits the predicate is a different fault, caught
    by the metric and time repairs.
    """
    if not _SUPERLATIVE_RE.search(question or ""):
        return None
    if re.search(r"\b(19|20)\d{2}\b", question or ""):
        return None
    if "v_annual_metrics" not in sql.lower():
        return None
    if re.search(r"\bfiscal_year\b\s*(?:=|between|in\b|>|<)", sql, re.IGNORECASE):
        return None
    return (
        "this question compares companies but names no year, and the query "
        "has no fiscal_year filter, so it returns every year for every "
        "company and the comparison is between different periods. Add a "
        "fiscal_year filter for a single year."
    )


def invented_text_column(sql: str) -> str | None:
    """Refuse a query that writes commentary into a column.

    Hybrid questions ask for figures AND an explanation, and the explanation
    half lands in the SQL prompt along with the rest. Asked to "show
    Microsoft's operating income over time and explain what the filing says
    about it" the model selected ``description AS filing_comment``, a column
    that does not exist. Asked about Intel it built one:

        CASE WHEN metric = 'net_income' THEN 'Intel Corporation'
             ELSE 'Unknown' END AS company_name,
        CONCAT('Net Income:', CAST(value AS TEXT)) AS description

    That query runs. It returns five real rows, with ``fiscal_year`` dropped
    on the way through the CTE and a text label in its place, so the chart put
    "Net Income:19868000000" on the x axis and the narration, left with no
    years at all, supplied its own: 1986 and 2011.

    None of it is a SQL error, which is why it needs a guard of its own. The
    explanation comes from the retrieval specialist. SQL's job here is the
    figures, and a chart label is always a column that already exists.
    """
    for pattern, what in _TEXT_BUILDING_RE:
        if pattern.search(sql):
            return (
                f"the query builds a text column using {what}. Select only "
                "the columns listed in the schema. If the question also asks "
                "for an explanation, ignore that half: it is answered from "
                "the filing text, not from SQL."
            )
    return None


#: The ORDER BY clause and its keys, stopping before LIMIT. Group 1 is the key
#: list, so a key can be appended without reparsing the statement.
_ORDER_BY_RE = re.compile(
    r"\border\s+by\b(.*?)(?=\blimit\b|$)", re.IGNORECASE | re.DOTALL
)
_LIMIT_TAIL_RE = re.compile(r"\s*\blimit\b\s+\d+\s*;?\s*$", re.IGNORECASE)


def enforce_time_order(sql: str, column: str = "fiscal_year") -> str | None:
    """Make the time column the last ORDER BY key, ascending.

    A projection can carry the year and still come back shuffled. Asked to
    compare net income for Meta and Alphabet over time the model wrote
    ``ORDER BY ticker, metric`` with no year in it, so each company's rows
    arrived in whatever order the table yielded. Narration reads the ends of a
    series off the row list and reported GOOGL falling 24.25% from 2025 to
    2024: both figures real, the percentage correct between them, the years
    back to front. Every check passed, because nothing in the sentence was
    invented. Only the order was wrong, and order is a claim too.

    Sorting rows cannot change which rows are returned, so this is safe
    wherever there is no aggregation; with aggregation the query is left alone.
    The key is appended rather than prepended, which keeps whatever grouping
    the model asked for: ``ORDER BY ticker, fiscal_year`` still reads company
    by company, one series at a time.
    """
    if _AGGREGATE_RE.search(sql):
        return None
    from_at = re.search(r"\bfrom\b", sql, re.IGNORECASE)
    head = sql[: from_at.start()] if from_at else sql
    if not re.search(rf"\b{re.escape(column)}\b", head, re.IGNORECASE):
        return None  # not in the projection, so there is nothing to order by

    match = _ORDER_BY_RE.search(sql)
    if match:
        keys = match.group(1)
        if re.search(rf"\b{re.escape(column)}\b", keys, re.IGNORECASE):
            return None  # already ordered by it, in whichever position
        # Trailing whitespace belongs to the statement, not to the last key.
        at = match.end(1) - (len(keys) - len(keys.rstrip()))
        return sql[:at] + f", {column}" + sql[at:]

    # No ORDER BY at all. Order by whatever identifying columns are projected,
    # then by the year, so a multi-company result still groups per company.
    leading = [
        name for name in ("ticker", "metric")
        if re.search(rf"\b{name}\b", head, re.IGNORECASE)
    ]
    clause = " ORDER BY " + ", ".join([*leading, column])
    tail = _LIMIT_TAIL_RE.search(sql)
    if tail:
        return sql[: tail.start()] + clause + sql[tail.start():]
    return sql.rstrip().rstrip(";") + clause


def repair_literals(sql: str, fixes: dict[str, str]) -> str:
    """Replace identifier literals in place.

    Deterministic rather than asking the model again. The retry path exists and
    was given the correction, and the model wrote ``ADB`` a second time anyway.
    When the right value is already known there is nothing to generate: these
    are quoted identifiers, so a literal substitution is exact.
    """
    out = sql
    for bad, good in fixes.items():
        out = out.replace(f"'{bad}'", f"'{good}'")
    return out


def suggest_ticker(bad: str, allowed: Sequence[str]) -> str | None:
    """The real ticker this one was probably meant to be, or None.

    A prefix match first, because that is the failure actually seen: asked
    about Adobe the model wrote `ticker = 'ADB'`, which is ADBE with the last
    letter missing. Then a general close match, which catches a transposition
    or a single wrong letter. No match means the company is not in the corpus
    at all, which is a different answer and needs a different message.
    """
    import difflib

    if not bad or not allowed:
        return None
    upper = bad.upper()
    prefixed = [t for t in allowed if t.upper().startswith(upper) and t.upper() != upper]
    if len(prefixed) == 1:
        return prefixed[0]
    close = difflib.get_close_matches(upper, [t.upper() for t in allowed],
                                      n=1, cutoff=0.75)
    if close:
        for t in allowed:
            if t.upper() == close[0]:
                return t
    return None


def unknown_tickers(sql: str, allowed: Sequence[str]) -> list[str]:
    """Referenced tickers that are not in the corpus."""
    if not allowed:
        return []
    known = {t.upper() for t in allowed}
    return [t for t in tickers_referenced(sql) if t.upper() not in known]


#: Periods this corpus cannot express. Every fact is annual: one value per
#: company, fiscal year and metric. Nothing finer exists, and nothing finer can
#: be derived from what is stored.
_SUBANNUAL_RE = re.compile(
    r"\b(?:q[1-4]|quarter|quarters|quarterly|half[- ]year|semi[- ]?annual|"
    r"month|months|monthly|week|weekly|day|daily|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)


#: Financial concepts people ask for that this corpus does not hold, each as a
#: phrase so it cannot swallow a metric that does exist. "free cash flow" is
#: listed, "cash flow" is not, because ``operating_cash_flow`` is real.
#:
#: These are the dangerous ones precisely because they are PLAUSIBLE. Asked for
#: Apple's EBITDA the model wrote `metric = 'operating_income'` and the
#: narration reported $133.1 billion as EBITDA. Every guard passed it: the
#: metric is real, the ticker is real, the figure is real. Only the label was
#: a lie, and no check on identifiers or figures can see a wrong label.
UNSUPPORTED_CONCEPTS: tuple[tuple[str, str], ...] = (
    (r"\bebitda\b", "EBITDA"),
    (r"\bebit\b", "EBIT"),
    (r"\bfree cash flow\b|\bfcf\b", "free cash flow"),
    (r"\b(?:gross|operating|net|profit|ebitda)\s+margins?\b|\bmargins?\b", "margins"),
    (r"\bheadcount\b|\b(?:number of )?employees\b|\bemployee count\b", "headcount"),
    (r"\bmarket cap(?:italisation|italization)?\b", "market capitalisation"),
    (r"\bp/e\b|\bprice[- ]to[- ]earnings\b|\bvaluation multiple\b", "valuation multiples"),
    (r"\bdividend yield\b|\bpayout ratio\b", "dividend yield"),
    (r"\bro(?:e|a|ic|i)\b|\breturn on (?:equity|assets|invested capital)\b",
     "return ratios"),
    (r"\bworking capital\b", "working capital"),
    (r"\bbook value\b", "book value"),
    (r"\barr\b|\bannual recurring revenue\b|\bbacklog\b|\brpo\b",
     "ARR and backlog"),
    (r"\bguidance\b|\bforecast(?:ed)?\b|\boutlook\b|\bnext year\b",
     "forward guidance"),
    (r"\bsegments?\b|\bby product line\b|\bproduct vs\.? service\b|"
     r"\bdata cent(?:er|re)\b|\bgaming revenue\b|\bcloud revenue\b",
     "segment breakdowns"),
)

_UNSUPPORTED_RE = tuple(
    (re.compile(pattern, re.IGNORECASE), label)
    for pattern, label in UNSUPPORTED_CONCEPTS
)


def unsupported_concept(question: str) -> str | None:
    """A financial concept this corpus cannot express, or None.

    Checked against the question, like the period guard and for the same
    reason: the damage is done before the query runs. A metric that does not
    exist is not refused by the metric check, because the model does not ask
    for a metric that does not exist. It quietly asks for a different one.
    """
    for pattern, label in _UNSUPPORTED_RE:
        if pattern.search(question or ""):
            return label
    return None


def subannual_period(question: str) -> str | None:
    """The sub-annual period this question asks for, or None.

    Checked against the QUESTION before any SQL is generated, because the
    failure it prevents happens upstream of the query. Asked "what was the best
    quarter of Cisco in 2023", the model wrote valid SQL over annual rows and
    the narration answered "Q4, with revenue of $57.0 billion". That figure is
    Cisco's annual revenue, correctly retrieved, and the grounding check passed
    it because the number is real. What was invented is the period around it,
    and no check on figures can catch an invented period.

    A stricter guard than it looks, and deliberately so: there is no
    reconstruction of quarters from annual data, so there is nothing to attempt.
    """
    match = _SUBANNUAL_RE.search(question or "")
    return match.group(0).lower() if match else None


def unknown_metrics(sql: str, allowed: Sequence[str]) -> list[str]:
    """Referenced metrics that the corpus does not hold.

    Worth catching before execution rather than after. An unmapped name runs
    fine and returns zero rows, which is indistinguishable from "this company
    has no data" and was being narrated as though it were an answer: "Apple's
    headcount in 2025 was 14.8 billion shares", "the Free Cash Flow margin for
    all 16 companies remains at $0.00". Retrying does not help either, because
    no rewording of the query conjures a metric that was never ingested.
    """
    if not allowed:
        return []
    known = {m.lower() for m in allowed}
    return [m for m in metrics_referenced(sql) if m.lower() not in known]


@dataclass
class SqlAttempt:
    attempt: int
    raw_response: str
    sql: str | None
    error: str | None
    stage: str  # generate | validate | execute | ok
    seconds: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class SqlResult:
    ok: bool
    rows: list[dict[str, Any]] = field(default_factory=list)
    sql: str | None = None
    attempts: list[SqlAttempt] = field(default_factory=list)
    error: str | None = None
    row_count: int = 0
    truncated: bool = False
    seconds: float = 0.0
    #: Identifier literals corrected in place, bad name to good. Recorded
    #: rather than hidden: the demo trace should show that the model wrote
    #: 'ADB' and the resolver fixed it, not pretend the model got it right.
    repairs: dict[str, str] = field(default_factory=dict)
    #: The question cannot be answered from this corpus at all, as opposed to
    #: the query having gone wrong. The caller needs the distinction: one is
    #: worth saying plainly to the user, the other is worth retrying.
    unanswerable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "sql": self.sql,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "error": self.error,
            "unanswerable": self.unanswerable,
            "repairs": self.repairs,
            "seconds": round(self.seconds, 4),
            "n_attempts": len(self.attempts),
            "attempts": [
                {
                    "attempt": a.attempt, "stage": a.stage,
                    "sql": a.sql, "error": a.error,
                    "seconds": round(a.seconds, 4), "warnings": a.warnings,
                }
                for a in self.attempts
            ],
        }


RETRY_PREAMBLE = """\
Your previous SQL was rejected. Fix it and return only corrected SQL.

Previous SQL:
{sql}

Error:
{error}

Remember: one SELECT statement, only the permitted relations, exact metric names,
and include a LIMIT."""


@dataclass
class SqlSpecialist:
    backend: Any
    card: SchemaCard = field(default_factory=static_card)
    #: Returns a read-only DB connection. Injected so tests can supply a fake and
    #: so the specialist never holds a read-write handle.
    connect: Callable[[], Any] | None = None
    row_limit: int = 500
    max_attempts: int = 2
    max_new_tokens: int = 400

    def run(self, question: str) -> SqlResult:
        started = time.perf_counter()
        result = SqlResult(ok=False)

        # Before anything else, and before a token is generated: a question
        # about a period finer than a year cannot be answered from annual
        # facts, and attempting it produces a real figure under an invented
        # label. See subannual_period.
        period = subannual_period(question)
        if period:
            message = (
                f"this corpus is annual: one figure per company, fiscal year "
                f"and metric. There is no {period} data in it, and none can be "
                f"derived from what is stored. Quarterly figures are reported "
                f"in 10-Q filings, which were not ingested."
            )
            result.error = message
            result.unanswerable = True
            result.attempts.append(SqlAttempt(
                1, "", None, message, "period", time.perf_counter() - started))
            result.seconds = time.perf_counter() - started
            return result

        concept = unsupported_concept(question)
        if concept:
            available = ", ".join(sorted(self.card.metrics))
            message = (
                f"{concept} is not stored in this corpus. It holds reported "
                f"annual figures only, not ratios or breakdowns derived from "
                f"them. Available metrics: {available}."
            )
            result.error = message
            result.unanswerable = True
            result.attempts.append(SqlAttempt(
                1, "", None, message, "concept", time.perf_counter() - started))
            result.seconds = time.perf_counter() - started
            return result

        system = self.card.render()
        # Only the figures half reaches the prompt. A hybrid question asks for
        # an explanation too, and a text-to-SQL model asked for an explanation
        # will write one into a column. See ``numeric_half``.
        asked = numeric_half(question)
        if asked != question:
            result.repairs["<question>"] = asked
        user = f"Question: {asked}\nSQL:"

        for attempt in range(1, self.max_attempts + 1):
            step = time.perf_counter()
            try:
                raw = self.backend.generate(system, user, max_new_tokens=self.max_new_tokens)
            except Exception as exc:
                result.attempts.append(SqlAttempt(
                    attempt, "", None, f"{type(exc).__name__}: {exc}",
                    "generate", time.perf_counter() - step,
                ))
                result.error = f"generation failed: {exc}"
                break

            try:
                validated: ValidationResult = validate_sql(raw, row_limit=self.row_limit)
            except UnsafeSQL as exc:
                result.attempts.append(SqlAttempt(
                    attempt, raw, None, str(exc), "validate",
                    time.perf_counter() - step,
                ))
                result.error = str(exc)
                user = RETRY_PREAMBLE.format(sql=raw.strip()[:800], error=str(exc))
                continue

            # -- schema semantics, before touching the database ------------
            # A metric the corpus does not hold is final: say so and stop.
            # Spending a retry on it costs five seconds of generation and
            # arrives at the same empty set, and the honest answer is a list of
            # what IS available rather than another attempt.
            missing = unknown_metrics(validated.sql, self.card.metrics)
            if missing:
                # A name written differently is not a missing metric. Repair it
                # here rather than spending a retry the model may ignore.
                repairs = {m: suggest_metric(m, self.card.metrics)
                           for m in missing}
                repairs = {k: v for k, v in repairs.items() if v}
                # Nothing close enough to be a typo, but the QUESTION may name
                # a metric plainly. "Show Meta's revenue trend and what
                # management attributes it to" came back filtering on
                # metric = 'other', which is not a near miss for anything and
                # was refused as unanswerable. The question says revenue. The
                # corpus has revenue. Refusing it was the system being wrong
                # about itself, so the question's own metric is written in,
                # the same way a missing filter is.
                if len(missing) == 1 and not repairs:
                    named = metric_in_question(question, self.card.metrics)
                    if named:
                        repairs = {missing[0]: named}
                if repairs:
                    validated = replace(
                        validated, sql=repair_literals(validated.sql, repairs))
                    result.repairs.update(repairs)
                    missing = unknown_metrics(validated.sql, self.card.metrics)

            if missing:
                elapsed = time.perf_counter() - step
                available = ", ".join(sorted(self.card.metrics))
                message = (
                    f"the corpus has no metric named "
                    f"{', '.join(repr(m) for m in missing)}. "
                    f"Available metrics: {available}."
                )
                result.attempts.append(SqlAttempt(
                    attempt, raw, validated.sql, message, "unknown_metric",
                    elapsed, validated.warnings,
                ))
                result.error = message
                result.unanswerable = True
                break

            # A ticker the corpus lacks splits two ways, and the split is the
            # useful part. If it looks like a near miss for a real one, the
            # model mistyped an identifier it could get right, so it is worth a
            # retry with the correction attached: asked about Adobe it wrote
            # `ticker = 'ADB'` and the query matched nothing. If nothing is
            # close, the company genuinely is not in these sixteen filers, and
            # no rewording changes that.
            companies = tuple(getattr(self.card, "companies", ()))
            known = [t for t, _ in companies]
            bad_tickers = unknown_tickers(validated.sql, known)
            if bad_tickers:
                # Two ways to find the right one, both certain rather than
                # generative: a near miss by spelling (ADB for ADBE), or the
                # company's name in the question itself (Broadcom for AVGO,
                # where the model reached for a ticker retired in 2018).
                repairs: dict[str, str] = {}
                for t in bad_tickers:
                    fixed = (suggest_ticker(t, known)
                             or suggest_ticker_from_question(question, companies))
                    if fixed:
                        repairs[t] = fixed
                if repairs:
                    validated = replace(
                        validated, sql=repair_literals(validated.sql, repairs))
                    result.repairs.update(repairs)
                    bad_tickers = unknown_tickers(validated.sql, known)

            if bad_tickers:
                elapsed = time.perf_counter() - step
                message = (
                    f"this corpus does not cover "
                    f"{', '.join(repr(t) for t in bad_tickers)}. "
                    f"It holds: {', '.join(known)}."
                )
                result.attempts.append(SqlAttempt(
                    attempt, raw, validated.sql, message, "unknown_ticker",
                    elapsed, validated.warnings,
                ))
                result.error = message
                result.unanswerable = True
                break

            # Commentary written into a column. Not a SQL error, not a wrong
            # figure, and it wrecks the chart and the narration both. There is
            # nothing to repair deterministically, because the query the model
            # should have written is a different query, so this goes back with
            # the reason.
            built_text = (invented_text_column(validated.sql)
                          or ranking_without_a_year(question, validated.sql))
            if built_text:
                elapsed = time.perf_counter() - step
                result.attempts.append(SqlAttempt(
                    attempt, raw, validated.sql, built_text, "semantics",
                    elapsed, validated.warnings,
                ))
                result.error = built_text
                user = RETRY_PREAMBLE.format(sql=validated.sql, error=built_text)
                continue

            # A missing metric filter is recoverable. If the question names
            # exactly one metric the predicate is knowable, so it is written
            # in rather than asked for: the retry was given this reason twice
            # for "Show revenue for Apple, Microsoft and NVIDIA" and produced
            # the same unfiltered query both times.
            needs_filter = missing_metric_filter(validated.sql)
            if needs_filter:
                named = metric_in_question(question, self.card.metrics)
                if named:
                    patched = inject_metric_predicate(validated.sql, named)
                    if patched and not missing_metric_filter(patched):
                        validated = replace(validated, sql=patched)
                        result.repairs["<metric filter>"] = named
                        needs_filter = None

            # A series question whose rows carry no year cannot answer it: the
            # chart has nothing to put on the x axis and collapses the values.
            if not needs_filter and wants_a_series(question):
                patched = inject_time_column(validated.sql)
                if patched:
                    validated = replace(validated, sql=patched)
                    result.repairs["<time column>"] = "fiscal_year"

            # Having the year in the projection is not the same as having the
            # rows in year order, and the narration reads the series off the
            # row order. Applied to every query that projects the year, not
            # only to one the repair above touched.
            if not needs_filter:
                patched = enforce_time_order(validated.sql)
                if patched:
                    # This repair rewrites a clause rather than adding a column,
                    # so the result goes back through the validator. A repair
                    # that produced unsafe SQL would be worse than no repair.
                    try:
                        validated = validate_sql(patched, row_limit=self.row_limit)
                        result.repairs["<time order>"] = "fiscal_year"
                    except UnsafeSQL:
                        pass

            if needs_filter:
                elapsed = time.perf_counter() - step
                result.attempts.append(SqlAttempt(
                    attempt, raw, validated.sql, needs_filter, "semantics",
                    elapsed, validated.warnings,
                ))
                result.error = needs_filter
                user = RETRY_PREAMBLE.format(sql=validated.sql, error=needs_filter)
                continue

            # A year the corpus does not reach is answerable, just not with a
            # figure, and the answer is the coverage rather than the generic
            # empty-set paragraph. Checked before execution because the query
            # is valid and would simply return nothing.
            coverage = getattr(self.card, "year_range", None)
            outside = years_outside_coverage(validated.sql, coverage)
            if outside:
                elapsed = time.perf_counter() - step
                low, high = coverage
                message = (
                    f"the corpus does not reach "
                    f"{', '.join(str(y) for y in outside)}. "
                    f"It holds fiscal years {low} to {high}, from the 10-K "
                    f"filings that were ingested."
                )
                result.attempts.append(SqlAttempt(
                    attempt, raw, validated.sql, message, "year_coverage",
                    elapsed, validated.warnings,
                ))
                result.error = message
                result.unanswerable = True
                break

            rows, exec_error = self._execute(validated.sql)
            elapsed = time.perf_counter() - step
            if exec_error is not None:
                result.attempts.append(SqlAttempt(
                    attempt, raw, validated.sql, exec_error, "execute", elapsed,
                    validated.warnings,
                ))
                result.error = exec_error
                user = RETRY_PREAMBLE.format(sql=validated.sql, error=exec_error)
                continue

            # The query ran and the rows are real. They are still unusable if
            # nothing says which period each belongs to. See
            # ``result_lacks_time``.
            ambiguous = result_lacks_time(rows)
            if ambiguous:
                result.attempts.append(SqlAttempt(
                    attempt, raw, validated.sql, ambiguous, "shape", elapsed,
                    validated.warnings,
                ))
                result.error = ambiguous
                user = RETRY_PREAMBLE.format(sql=validated.sql, error=ambiguous)
                continue

            result.attempts.append(SqlAttempt(
                attempt, raw, validated.sql, None, "ok", elapsed, validated.warnings
            ))
            result.ok = True
            result.rows = rows
            result.sql = validated.sql
            result.row_count = len(rows)
            result.truncated = len(rows) >= self.row_limit
            result.error = None
            break

        # Every attempt failed, and the question was not one of the ones ruled
        # out as unanswerable. If it names one metric and a company, the query
        # is knowable without a model, so it is written here rather than
        # handing the reader a parser error for a question the corpus can
        # answer. See ``fallback_query``.
        if not result.ok and not result.unanswerable:
            canned = fallback_query(
                question, self.card.metrics,
                getattr(self.card, "companies", ()), self.row_limit)
            if canned:
                step = time.perf_counter()
                rows, exec_error = self._execute(canned)
                elapsed = time.perf_counter() - step
                result.attempts.append(SqlAttempt(
                    len(result.attempts) + 1, "", canned, exec_error,
                    "fallback" if exec_error else "ok", elapsed, [],
                ))
                if exec_error is None and rows and not result_lacks_time(rows):
                    result.ok = True
                    result.rows = rows
                    result.sql = canned
                    result.row_count = len(rows)
                    result.truncated = len(rows) >= self.row_limit
                    result.error = None
                    result.repairs["<fallback query>"] = (
                        "generated SQL failed; answered from the question's "
                        "own metric and company"
                    )

        result.seconds = time.perf_counter() - started
        return result

    def _execute(self, sql: str) -> tuple[list[dict[str, Any]], str | None]:
        if self.connect is None:
            return [], (
                "no database connection was configured for the SQL specialist "
                "(SqlSpecialist.connect is None)"
            )
        try:
            conn = self.connect()
        except Exception as exc:
            return [], f"could not connect to the database: {exc}"
        try:
            from chartgen.db.engine import fetch_dicts

            return fetch_dicts(conn, sql), None
        except Exception as exc:
            # The message is handed back to the model, so it must describe the
            # problem rather than leak a stack trace into the prompt.
            return [], f"{type(exc).__name__}: {str(exc).strip()[:400]}"
        finally:
            try:
                conn.close()
            except Exception:
                pass

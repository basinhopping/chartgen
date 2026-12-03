"""The schema description the SQL specialist is given.

This text matters more to end-to-end accuracy than the model choice does. A
text-to-SQL prompt fails in predictable ways, and each one is a prompt problem
rather than a model problem:

* **Too much schema.** Dump every table and column and the model picks the base
  ``facts`` table, forgets that restatements duplicate rows, and double-counts.
  Only the curated views are offered here, and ``v_annual_metrics`` is named as
  the default.
* **Unknown vocabulary.** The model cannot guess that revenue is stored under
  ``metric = 'revenue'`` rather than ``'Revenues'`` or
  ``'RevenueFromContractWithCustomerExcludingAssessedTax'``. The live metric list
  is therefore injected, not described.
* **No examples.** Few-shot pairs fix more errors per token than any amount of
  prose about the schema.
* **Ambiguous units.** ``value`` is in the unit named by ``unit``; mixing USD and
  USD/shares in one SUM produces a confident wrong number.

``from_connection`` reads the live metric list and company list so the card
cannot drift from the database. ``static_card`` is the offline version used by
tests and by the stub backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

SCHEMA_PREAMBLE = """\
You write PostgreSQL SELECT queries against a database of SEC 10-K filings.

RELATION TO USE

v_annual_metrics -- one row per company, fiscal year and metric. Use this for
almost every numeric question.

  ticker       text     e.g. 'AAPL'
  company      text     e.g. 'Apple Inc.'
  cik          text     10-digit zero-padded SEC identifier
  fiscal_year  integer  e.g. 2024
  metric       text     see METRICS below; exact match required
  unit         text     'USD', 'USD/shares' or 'shares'
  value        numeric  the reported figure, in `unit`
  period_end   date     last day of the fiscal period

Supporting relations, only when needed:
  companies  (cik, ticker, name, sic, sic_description)
  v_coverage (cik, ticker, company, filings_10k, metrics_available, first_year,
              last_year, chunks_item1a, chunks_item7)

RULES

1. Output exactly one SELECT statement. No INSERT, UPDATE, DELETE or DDL.
2. Query only the relations listed above.
3. `metric` must match one of the METRICS values exactly. Never invent a metric
   name and never use a us-gaap concept name.
4. Never aggregate across different `unit` values in one expression.
5. Always return the columns a chart needs: a label (ticker or fiscal_year), and
   a numeric value. Order time series by fiscal_year.
6. Include a LIMIT. Use 500 or fewer.
7. Return only SQL. No explanation, no commentary.
8. Select only the columns listed above. Never invent one, and never BUILD a
   text column with CASE ... THEN 'some text', CONCAT or ||. Every label a
   chart needs is already a column.
9. A question may also ask what the filing says, or why a figure moved.
   Ignore that half. It is answered from the filing text by a separate step,
   and a query that tries to answer it returns commentary where the chart
   expects a year.
"""


@dataclass
class SchemaCard:
    metrics: tuple[str, ...]
    companies: tuple[tuple[str, str], ...] = ()
    year_range: tuple[int, int] | None = None
    examples: tuple[tuple[str, str], ...] = ()

    def render(self, max_companies: int = 40, include_examples: bool = True) -> str:
        parts = [SCHEMA_PREAMBLE, "METRICS (exact values for the `metric` column)"]
        parts.append("")
        # Wrapped rather than one-per-line: the list is long and vertical space
        # in a prompt pushes the examples out of attention.
        line = "  "
        for metric in self.metrics:
            if len(line) + len(metric) + 2 > 92:
                parts.append(line.rstrip())
                line = "  "
            line += f"{metric}, "
        if line.strip():
            parts.append(line.rstrip().rstrip(","))
        parts.append("")

        if self.companies:
            shown = self.companies[:max_companies]
            parts.append(f"COMPANIES IN THE CORPUS ({len(self.companies)} total)")
            parts.append("")
            line = "  "
            for ticker, name in shown:
                entry = f"{ticker} ({name})"
                if len(line) + len(entry) + 2 > 92:
                    parts.append(line.rstrip())
                    line = "  "
                line += f"{entry}, "
            if line.strip():
                parts.append(line.rstrip().rstrip(","))
            if len(self.companies) > max_companies:
                parts.append(f"  ... and {len(self.companies) - max_companies} more")
            parts.append("")

        if self.year_range:
            parts.append(
                f"FISCAL YEARS AVAILABLE: {self.year_range[0]} to {self.year_range[1]}"
            )
            parts.append("")

        if include_examples and self.examples:
            parts.append("EXAMPLES")
            parts.append("")
            for question, sql in self.examples:
                parts.append(f"Question: {question}")
                parts.append("SQL:")
                parts.append(sql.strip())
                parts.append("")
        return "\n".join(parts).rstrip() + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": list(self.metrics),
            "n_companies": len(self.companies),
            "year_range": list(self.year_range) if self.year_range else None,
            "n_examples": len(self.examples),
        }


#: Few-shot pairs. Chosen to cover the query shapes that actually come up, each
#: demonstrating one thing the model otherwise gets wrong: exact metric strings,
#: ordering a time series, a cross-company ranking, a growth calculation needing
#: a self-join, and a filter on the curated metric vocabulary.
DEFAULT_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        "What was Apple's revenue in 2023?",
        """SELECT ticker, fiscal_year, value, unit
FROM v_annual_metrics
WHERE ticker = 'AAPL' AND metric = 'revenue' AND fiscal_year = 2023
LIMIT 500""",
    ),
    (
        "Plot Microsoft's total assets over the last 5 years",
        """SELECT fiscal_year, value, unit
FROM v_annual_metrics
WHERE ticker = 'MSFT' AND metric = 'total_assets'
ORDER BY fiscal_year
LIMIT 500""",
    ),
    (
        "Which company had the highest net income in 2024?",
        """SELECT ticker, company, value, unit
FROM v_annual_metrics
WHERE metric = 'net_income' AND fiscal_year = 2024
ORDER BY value DESC
LIMIT 500""",
    ),
    (
        "What is NVIDIA's revenue growth rate from 2022 to 2024?",
        """WITH r AS (
  SELECT fiscal_year, value
  FROM v_annual_metrics
  WHERE ticker = 'NVDA' AND metric = 'revenue'
    AND fiscal_year IN (2022, 2024)
)
SELECT
  MAX(CASE WHEN fiscal_year = 2022 THEN value END) AS value_2022,
  MAX(CASE WHEN fiscal_year = 2024 THEN value END) AS value_2024,
  ROUND(
    100.0 * (MAX(CASE WHEN fiscal_year = 2024 THEN value END)
           - MAX(CASE WHEN fiscal_year = 2022 THEN value END))
    / NULLIF(MAX(CASE WHEN fiscal_year = 2022 THEN value END), 0)
  , 2) AS growth_pct
FROM r
LIMIT 500""",
    ),
    (
        "Compare revenue and net income for Apple and Microsoft in 2024",
        """SELECT ticker, metric, value, unit
FROM v_annual_metrics
WHERE ticker IN ('AAPL', 'MSFT')
  AND metric IN ('revenue', 'net_income')
  AND fiscal_year = 2024
ORDER BY ticker, metric
LIMIT 500""",
    ),
    (
        "How much did Apple spend on research and development in 2023?",
        """SELECT ticker, fiscal_year, value, unit
FROM v_annual_metrics
WHERE ticker = 'AAPL'
  AND metric = 'research_and_development'
  AND fiscal_year = 2023
LIMIT 500""",
    ),
)


def static_card() -> SchemaCard:
    """Offline card built from the curated metric map."""
    from chartgen.ingest.xbrl import available_metrics

    return SchemaCard(
        metrics=tuple(available_metrics()),
        companies=(),
        year_range=None,
        examples=DEFAULT_EXAMPLES,
    )


def from_connection(conn, examples: Sequence[tuple[str, str]] | None = None) -> SchemaCard:
    """Build the card from the live database.

    Reads the metric vocabulary and company list that are actually present, so
    the prompt can never offer a metric with no rows behind it -- which produces
    valid SQL returning zero rows, the most confusing failure for a user.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT metric FROM v_annual_metrics ORDER BY metric")
        metrics = tuple(r[0] for r in cur.fetchall())
        cur.execute(
            "SELECT ticker, company FROM v_coverage "
            "WHERE ticker IS NOT NULL AND metrics_available > 0 ORDER BY ticker"
        )
        companies = tuple((r[0], r[1]) for r in cur.fetchall())
        cur.execute(
            "SELECT MIN(fiscal_year), MAX(fiscal_year) FROM v_annual_metrics"
        )
        row = cur.fetchone()
        year_range = (int(row[0]), int(row[1])) if row and row[0] is not None else None

    if not metrics:
        # An empty database would otherwise produce a card promising nothing,
        # and the model would hallucinate metric names to fill the gap.
        return static_card()

    return SchemaCard(
        metrics=metrics,
        companies=companies,
        year_range=year_range,
        examples=tuple(examples) if examples is not None else DEFAULT_EXAMPLES,
    )

"""companyfacts to normalized fact rows, plus the curated metric map.

Payload shape (from data.sec.gov/api/xbrl/companyfacts)::

    {
      "cik": 320193,
      "entityName": "Apple Inc.",
      "facts": {
        "us-gaap": {
          "Revenues": {
            "label": "...", "description": "...",
            "units": {
              "USD": [
                {"start": "2022-10-01", "end": "2023-09-30", "val": 383285000000,
                 "accn": "0000320193-23-000106", "fy": 2023, "fp": "FY",
                 "form": "10-K", "filed": "2023-11-03", "frame": "CY2023"}
              ]
            }
          }
        },
        "dei": { ... }
      }
    }

Two details that are easy to get wrong:

**``start`` is absent for instantaneous facts.** Balance-sheet items (Assets,
StockholdersEquity) are point-in-time and carry only ``end``; income and cash-flow
items carry both. ``is_instant`` is derived from that absence, and the database's
natural key uses ``UNIQUE NULLS NOT DISTINCT`` so instantaneous facts still
deduplicate -- with default NULL handling they would not.

**``fy``/``fp`` are the filing's fiscal frame, not the fact's period.** A 10-K
filed for FY2024 restates FY2023 and FY2022 figures, and those rows carry
``fy: 2024, fp: "FY"`` while describing earlier periods. So fiscal year is derived
from ``end``, not taken from ``fy``, or three years of history collapse onto one.
That one is silent: every number is real, they just land on the wrong year.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Iterable, Iterator

#: Curated metric map. Several concepts per metric because filers change tags
#: between years and across industries; the lowest priority present wins. Without
#: this, generated SQL has to guess exact us-gaap strings, which is the single
#: largest source of text-to-SQL error on financial data.
DEFAULT_METRIC_MAP: tuple[tuple[str, str, str, str, int], ...] = (
    # metric, taxonomy, concept, unit, priority
    ("revenue", "us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD", 10),
    ("revenue", "us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax", "USD", 15),
    ("revenue", "us-gaap", "Revenues", "USD", 20),
    ("revenue", "us-gaap", "SalesRevenueNet", "USD", 30),

    ("cost_of_revenue", "us-gaap", "CostOfRevenue", "USD", 10),
    ("cost_of_revenue", "us-gaap", "CostOfGoodsAndServicesSold", "USD", 20),

    ("gross_profit", "us-gaap", "GrossProfit", "USD", 10),
    ("operating_income", "us-gaap", "OperatingIncomeLoss", "USD", 10),

    ("net_income", "us-gaap", "NetIncomeLoss", "USD", 10),
    ("net_income", "us-gaap", "ProfitLoss", "USD", 20),

    ("earnings_per_share", "us-gaap", "EarningsPerShareDiluted", "USD/shares", 10),
    ("earnings_per_share", "us-gaap", "EarningsPerShareBasic", "USD/shares", 20),

    ("total_assets", "us-gaap", "Assets", "USD", 10),
    ("total_liabilities", "us-gaap", "Liabilities", "USD", 10),

    ("stockholders_equity", "us-gaap", "StockholdersEquity", "USD", 10),
    ("stockholders_equity", "us-gaap",
     "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "USD", 20),

    ("cash_and_equivalents", "us-gaap", "CashAndCashEquivalentsAtCarryingValue", "USD", 10),
    ("inventory", "us-gaap", "InventoryNet", "USD", 10),

    ("operating_cash_flow", "us-gaap",
     "NetCashProvidedByUsedInOperatingActivities", "USD", 10),
    ("capital_expenditure", "us-gaap",
     "PaymentsToAcquirePropertyPlantAndEquipment", "USD", 10),

    # Narrative-sounding metrics. These exist partly to support the contrastive
    # NUMERIC templates in the router dataset: questions about "research and
    # development" or "advertising" sound qualitative but resolve to a figure.
    ("research_and_development", "us-gaap", "ResearchAndDevelopmentExpense", "USD", 10),
    ("selling_general_administrative", "us-gaap",
     "SellingGeneralAndAdministrativeExpense", "USD", 10),
    ("advertising", "us-gaap", "AdvertisingExpense", "USD", 10),
    ("stock_based_compensation", "us-gaap", "ShareBasedCompensation", "USD", 10),
    ("restructuring", "us-gaap", "RestructuringCharges", "USD", 10),
    ("impairment", "us-gaap", "AssetImpairmentCharges", "USD", 10),

    ("long_term_debt", "us-gaap", "LongTermDebtNoncurrent", "USD", 10),
    ("long_term_debt", "us-gaap", "LongTermDebt", "USD", 20),

    ("shares_outstanding", "dei", "EntityCommonStockSharesOutstanding", "shares", 10),
)

#: Concepts worth ingesting. Everything in the metric map, which keeps the facts
#: table to the order of a few thousand rows per filer rather than the ~15k
#: concept-periods a large filer's companyfacts contains. Pass
#: ``concepts=None`` to ingest everything.
DEFAULT_CONCEPTS: frozenset[tuple[str, str]] = frozenset(
    (taxonomy, concept) for _, taxonomy, concept, _, _ in DEFAULT_METRIC_MAP
)


@dataclass(frozen=True)
class Fact:
    cik: str
    accession: str | None
    taxonomy: str
    concept: str
    label: str | None
    unit: str
    period_start: date | None
    period_end: date
    is_instant: bool
    fiscal_year: int | None
    fiscal_period: str | None
    form: str | None
    filed_date: date | None
    value: float | None

    def as_row(self) -> tuple:
        """Column order matches the INSERT in chartgen.ingest.load."""
        return (
            self.cik, self.accession, self.taxonomy, self.concept, self.label,
            self.unit, self.period_start, self.period_end, self.is_instant,
            self.fiscal_year, self.fiscal_period, self.form, self.filed_date,
            self.value,
        )


def _parse_date(raw: Any) -> date | None:
    if not raw:
        return None
    if isinstance(raw, date):
        return raw
    try:
        return datetime.strptime(str(raw), "%Y-%m-%d").date()
    except ValueError:
        return None


def _fiscal_year_from_period(end: date, start: date | None, is_instant: bool) -> int:
    """Fiscal year of the fact's own period, not of the filing that reported it.

    A period ending in the first half of a calendar year belongs to the fiscal
    year that mostly elapsed before it: a year ending 2024-01-31 is FY2023. The
    cutoff is June, which is the usual convention and matches how filers label
    their own fiscal years for retailers and others with non-December ends.
    """
    if is_instant or start is None:
        return end.year if end.month >= 6 else end.year - 1
    # For a duration, the year containing most of the period.
    midpoint = start + (end - start) / 2
    return midpoint.year


def iter_facts(
    payload: dict[str, Any],
    *,
    concepts: Iterable[tuple[str, str]] | None = DEFAULT_CONCEPTS,
    forms: Iterable[str] | None = ("10-K",),
    fiscal_periods: Iterable[str] | None = ("FY",),
    min_year: int | None = None,
) -> Iterator[Fact]:
    """Walk a companyfacts payload and yield normalized facts.

    Filters default to annual 10-K figures, which is what the chart surface
    needs. Pass ``forms=None`` to include 10-Qs, remembering that quarterly
    income-statement values are year-to-date and need differencing.
    """
    cik_raw = payload.get("cik")
    if cik_raw is None:
        raise ValueError("companyfacts payload has no 'cik'")
    cik = str(cik_raw).zfill(10) if str(cik_raw).isdigit() else str(cik_raw)

    allowed_concepts = set(concepts) if concepts is not None else None
    allowed_forms = {f.upper() for f in forms} if forms is not None else None
    allowed_periods = {p.upper() for p in fiscal_periods} if fiscal_periods is not None else None

    for taxonomy, concept_map in (payload.get("facts") or {}).items():
        for concept, body in (concept_map or {}).items():
            if allowed_concepts is not None and (taxonomy, concept) not in allowed_concepts:
                continue
            label = body.get("label")
            for unit, entries in (body.get("units") or {}).items():
                for entry in entries or []:
                    form = entry.get("form")
                    if allowed_forms is not None and str(form).upper() not in allowed_forms:
                        continue
                    fp = entry.get("fp")
                    if allowed_periods is not None and str(fp).upper() not in allowed_periods:
                        continue
                    end = _parse_date(entry.get("end"))
                    if end is None:
                        continue
                    # Absence of "start" is what marks an instantaneous fact.
                    has_start = "start" in entry and entry.get("start")
                    start = _parse_date(entry.get("start")) if has_start else None
                    is_instant = start is None
                    fiscal_year = _fiscal_year_from_period(end, start, is_instant)
                    if min_year is not None and fiscal_year < min_year:
                        continue
                    value = entry.get("val")
                    yield Fact(
                        cik=cik,
                        accession=entry.get("accn"),
                        taxonomy=taxonomy,
                        concept=concept,
                        label=label,
                        unit=unit,
                        period_start=start,
                        period_end=end,
                        is_instant=is_instant,
                        fiscal_year=fiscal_year,
                        fiscal_period=str(fp).upper() if fp else None,
                        form=str(form) if form else None,
                        filed_date=_parse_date(entry.get("filed")),
                        value=float(value) if isinstance(value, (int, float)) else None,
                    )


def deduplicate(facts: Iterable[Fact]) -> list[Fact]:
    """Keep the most recently filed value per natural key.

    The database view ``v_facts_latest`` does this too. Doing it here as well
    keeps the facts table smaller and makes the ingestion report's counts
    meaningful, and the two implementations agreeing is checked in the tests.
    """
    best: dict[tuple, Fact] = {}
    for fact in facts:
        key = (
            fact.cik, fact.taxonomy, fact.concept, fact.unit,
            fact.period_start, fact.period_end,
        )
        incumbent = best.get(key)
        if incumbent is None:
            best[key] = fact
            continue
        a = fact.filed_date or date.min
        b = incumbent.filed_date or date.min
        if a > b or (a == b and (fact.accession or "") > (incumbent.accession or "")):
            best[key] = fact
    return sorted(
        best.values(),
        key=lambda f: (f.cik, f.concept, f.period_end, f.unit),
    )


def coverage_summary(facts: Iterable[Fact]) -> dict[str, Any]:
    """What was actually extracted, for the ingestion report."""
    facts = list(facts)
    if not facts:
        return {"n_facts": 0, "concepts": 0, "year_range": None, "units": {}}
    years = [f.fiscal_year for f in facts if f.fiscal_year is not None]
    units: dict[str, int] = {}
    concepts: dict[str, int] = {}
    for f in facts:
        units[f.unit] = units.get(f.unit, 0) + 1
        concepts[f.concept] = concepts.get(f.concept, 0) + 1
    return {
        "n_facts": len(facts),
        "concepts": len(concepts),
        "year_range": [min(years), max(years)] if years else None,
        "units": dict(sorted(units.items(), key=lambda kv: -kv[1])),
        "top_concepts": dict(sorted(concepts.items(), key=lambda kv: -kv[1])[:15]),
        "n_instant": sum(1 for f in facts if f.is_instant),
        "n_duration": sum(1 for f in facts if not f.is_instant),
        "n_missing_value": sum(1 for f in facts if f.value is None),
    }


def metric_map_rows() -> list[tuple[str, str, str, str, int]]:
    return list(DEFAULT_METRIC_MAP)


def available_metrics() -> list[str]:
    seen: list[str] = []
    for metric, *_ in DEFAULT_METRIC_MAP:
        if metric not in seen:
            seen.append(metric)
    return seen

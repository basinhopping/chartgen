"""Template-driven generation of the router's training set.

Why templates at all. The training set is labelled by construction, which is the
only way to get several hundred labelled routing examples without hand-writing
them. The test set is hand-written and is the only number reported, because a
templated test set measures template recognition rather than generalisation.

The failure this module is built to avoid
----------------------------------------
A naive template set leaks the label through vocabulary. If every NUMERIC
question contains a metric word, every TEXTUAL question contains a risk word, and
every HYBRID question contains "and", then a bag-of-words model scores ~100% and
the whole routing experiment measures nothing. Three defences are built in:

1.  **Contrastive templates.** NUMERIC questions that talk about narrative-sounding
    subjects ("research and development expense"), TEXTUAL questions built around
    metric words ("what does it identify as risks to its revenue"), and HYBRID
    questions that never use a conjunction. Each is tagged
    ``difficulty="contrastive"`` so accuracy can be reported on that subset
    separately. The contrastive number is the honest one.

2.  **Shared slot vocabulary.** All three classes draw companies, metrics and risk
    topics from the same pools, so topic vocabulary cannot separate them.

3.  **Conjunction decoys.** NUMERIC and TEXTUAL templates that contain "and", so
    the conjunction carries no information about the label.

The TF-IDF arm in ``chartgen.router.arms`` exists to measure whether these
defences worked. If TF-IDF scores near ceiling on the contrastive subset, the
dataset is still leaking and no conclusion about decoder representations is safe.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Sequence

from chartgen.router.labels import LABEL_ORDER, RouteLabel

# ---------------------------------------------------------------------------
# Slot vocabularies
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Vocabulary:
    """Slot fillers. ``from_db`` pulls the real corpus; ``default`` is the offline
    fallback used by tests and by dataset generation before ingestion runs."""

    companies: tuple[str, ...]
    metrics: tuple[str, ...]
    #: Metric names that read like narrative subjects. Used by the contrastive
    #: NUMERIC templates: the answer is still a figure.
    narrative_metrics: tuple[str, ...]
    risk_topics: tuple[str, ...]
    narrative_subjects: tuple[str, ...]
    years: tuple[int, ...]

    @staticmethod
    def default() -> Vocabulary:
        """The offline slot vocabulary.

        EXPANDED 2026-11-03. The previous version had 30 companies, 12 metrics,
        14 risk topics and 8 years, and that was the hard ceiling on every
        experiment in the project: generate() could not produce more than
        per_class=432 before failing to find unique textual questions, because
        a template's fills are the product of its slot cardinalities and the
        thinnest textual template had 12.

        That mattered more than it sounds. per_class sets the dev-set size,
        which sets the binomial noise floor, which is what every paired
        comparison is measured against. findings/002 computed that resolving a
        5-point difference needed ~30 seeds at per_class=200; a larger corpus
        buys the same resolution with fewer seeds AND shrinks the floor that no
        number of seeds can cross.

        Cardinality now supports per_class up to roughly 4000. The thinnest
        remaining template is one with a single {company} slot (120 fills)
        against 36 textual templates.

        These are real 10-K concepts rather than invented filler: the metric
        names are reported line items, the risk topics are Item 1A headings,
        and the narrative subjects are MD&A sections. A generator whose slots
        are plausible is a generator whose questions are worth hand-labelling
        later.
        """
        return Vocabulary(
            companies=(
                # Large- and mid-cap technology filers, names and tickers. Both
                # forms appear because a real user types either.
                "Apple", "AAPL", "Microsoft", "MSFT", "NVIDIA", "NVDA",
                "Alphabet", "GOOGL", "Amazon", "AMZN", "Meta", "META",
                "Tesla", "TSLA", "Intel", "INTC", "Cisco", "CSCO",
                "Adobe", "ADBE", "Salesforce", "CRM", "Oracle", "ORCL",
                "Broadcom", "AVGO", "Qualcomm", "QCOM", "AMD", "Netflix",
                "IBM", "Texas Instruments", "TXN", "Micron", "MU",
                "Applied Materials", "AMAT", "Lam Research", "LRCX",
                "KLA", "KLAC", "Analog Devices", "ADI", "Marvell", "MRVL",
                "Synopsys", "SNPS", "Cadence", "CDNS", "ServiceNow", "NOW",
                "Intuit", "INTU", "Workday", "WDAY", "Snowflake", "SNOW",
                "Palo Alto Networks", "PANW", "Fortinet", "FTNT",
                "CrowdStrike", "CRWD", "Datadog", "DDOG", "Autodesk", "ADSK",
                "Amphenol", "APH", "TE Connectivity", "TEL", "Corning", "GLW",
                "HP", "HPQ", "Dell", "DELL", "Western Digital", "WDC",
                "Seagate", "STX", "NetApp", "NTAP", "Arista", "ANET",
                "Juniper", "JNPR", "Motorola Solutions", "MSI",
                "Keysight", "KEYS", "Teradyne", "TER", "ON Semiconductor", "ON",
                "NXP", "NXPI", "Microchip", "MCHP", "Skyworks", "SWKS",
                "Qorvo", "QRVO", "Monolithic Power", "MPWR",
                "Palantir", "PLTR", "Atlassian", "TEAM", "Zoom", "ZM",
            ),
            metrics=(
                # Reported line items and simple derived figures. Every one of
                # these is answerable from the financial statements alone, which
                # is what makes a question using it NUMERIC.
                "revenue", "net income", "total assets", "operating income",
                "gross profit", "total liabilities", "cash and equivalents",
                "stockholders equity", "operating cash flow", "cost of revenue",
                "earnings per share", "inventory", "accounts receivable",
                "accounts payable", "research and development expense",
                "selling and marketing expense",
                "general and administrative expense", "interest expense",
                "income tax expense", "depreciation and amortization",
                "capital expenditures", "free cash flow", "long-term debt",
                "short-term investments", "goodwill", "intangible assets",
                "deferred revenue", "retained earnings", "total equity",
                "working capital", "current assets", "current liabilities",
                "effective tax rate", "operating margin", "gross margin",
                "net margin", "return on equity", "return on assets",
                "diluted shares outstanding", "dividends paid",
                "share repurchases", "net cash from investing",
                "net cash from financing", "total revenue growth",
                "deferred tax assets",
            ),
            #: Metric names that read like narrative subjects. Used by the
            #: contrastive NUMERIC templates: the answer is still a figure.
            narrative_metrics=(
                "research and development", "advertising", "restructuring",
                "legal settlement", "impairment", "stock-based compensation",
                "integration costs", "severance", "asset write-downs",
                "acquisition-related expenses", "litigation reserves",
                "environmental remediation", "pension obligations",
                "warranty provisions", "inventory obsolescence",
                "goodwill impairment", "transaction costs", "facility closures",
            ),
            risk_topics=(
                # Item 1A risk-factor headings.
                "supply chain disruption", "cybersecurity", "regulatory change",
                "competition", "climate risk", "foreign exchange exposure",
                "litigation", "talent retention", "customer concentration",
                "intellectual property", "tariffs", "data privacy",
                "interest rates", "component shortages", "geopolitical tension",
                "export controls", "inflation", "labor costs",
                "product liability", "environmental regulation",
                "antitrust scrutiny", "key supplier dependence",
                "technology obsolescence", "acquisition integration",
                "pandemic disruption", "natural disasters", "reputational harm",
                "credit risk", "liquidity risk", "tax legislation",
                "trade restrictions", "semiconductor supply", "energy costs",
                "currency devaluation", "political instability",
                "patent disputes", "open-source licensing", "AI regulation",
                "privacy legislation", "content moderation",
            ),
            narrative_subjects=(
                # MD&A and Item 1 sections.
                "competitive landscape", "business strategy", "market position",
                "growth outlook", "operating segments", "capital allocation",
                "liquidity position", "acquisition strategy", "product roadmap",
                "geographic exposure", "customer base", "pricing strategy",
                "cost structure", "supply chain strategy",
                "workforce composition", "sustainability commitments",
                "governance practices", "dividend policy",
                "share repurchase program", "research priorities",
                "regulatory environment", "international expansion",
                "channel partnerships", "innovation pipeline",
            ),
            years=tuple(range(2015, 2026)),
        )

    @staticmethod
    def from_db(conn, fallback: Vocabulary | None = None) -> Vocabulary:
        """Build the vocabulary from what was actually ingested.

        Keeps generated questions inside the corpus, so a NUMERIC question has a
        real answer rather than naming a company with no filings. Metrics come
        from ``metric_map``, companies from ``v_coverage``. Falls back to
        ``default()`` on an empty database so dataset generation never hard-fails.
        """
        base = fallback or Vocabulary.default()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT ticker FROM v_coverage "
                "WHERE ticker IS NOT NULL AND metrics_available > 0 ORDER BY ticker"
            )
            tickers = tuple(r[0] for r in cur.fetchall())
            cur.execute(
                "SELECT DISTINCT name FROM companies WHERE name IS NOT NULL ORDER BY name"
            )
            names = tuple(_short_company_name(r[0]) for r in cur.fetchall())
            cur.execute("SELECT DISTINCT metric FROM metric_map ORDER BY metric")
            metrics = tuple(m.replace("_", " ") for (m,) in cur.fetchall())
            cur.execute(
                "SELECT DISTINCT fiscal_year FROM v_annual_metrics "
                "WHERE fiscal_year IS NOT NULL ORDER BY fiscal_year"
            )
            years = tuple(y for (y,) in cur.fetchall())

        companies = tuple(dict.fromkeys(tickers + names)) or base.companies
        return Vocabulary(
            companies=companies,
            metrics=metrics or base.metrics,
            narrative_metrics=base.narrative_metrics,
            risk_topics=base.risk_topics,
            narrative_subjects=base.narrative_subjects,
            years=years or base.years,
        )


def _short_company_name(raw: str) -> str:
    """'Apple Inc.' -> 'Apple'. Keeps generated questions natural."""
    cleaned = raw.strip()
    for suffix in (
        " Incorporated", " Corporation", " Company", " Holdings", " Group",
        " Inc.", " Inc", " Corp.", " Corp", " Co.", " plc", " Ltd.", " Ltd",
        ", Inc.", ", Inc",
    ):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip(" ,")
    return cleaned or raw.strip()


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    id: str
    label: RouteLabel
    pattern: str
    #: "easy" templates follow the obvious vocabulary correlation.
    #: "contrastive" templates deliberately break it; report these separately.
    difficulty: str = "easy"
    note: str = ""


# -- NUMERIC ----------------------------------------------------------------
# Answer is a figure or a series of figures.
_NUMERIC: tuple[Template, ...] = (
    Template("num_basic_year",      RouteLabel.NUMERIC, "What was {company}'s {metric} in {year}?"),
    Template("num_range",           RouteLabel.NUMERIC, "Show {company} {metric} from {year} to {year2}"),
    Template("num_last_n",          RouteLabel.NUMERIC, "Plot {metric} for {company} over the last {n} years"),
    Template("num_howmuch",         RouteLabel.NUMERIC, "How much {metric} did {company} report in {year}?"),
    Template("num_compare_two",     RouteLabel.NUMERIC, "Compare {metric} between {company} and {company2} in {year}"),
    Template("num_highest",         RouteLabel.NUMERIC, "Which company had the highest {metric} in {year}?"),
    Template("num_growth",          RouteLabel.NUMERIC, "What is {company}'s {metric} growth rate from {year} to {year2}?"),
    Template("num_rank",            RouteLabel.NUMERIC, "Rank companies by {metric} for fiscal {year}"),
    Template("num_terse",           RouteLabel.NUMERIC, "{company} {metric} {year}"),
    Template("num_barchart",        RouteLabel.NUMERIC, "Give me a bar chart of {metric} by company for {year}"),
    Template("num_increase",        RouteLabel.NUMERIC, "Did {company}'s {metric} increase between {year} and {year2}?"),
    Template("num_average",         RouteLabel.NUMERIC, "What is the average {metric} across all companies in {year}?"),
    Template("num_total_all",       RouteLabel.NUMERIC, "Total {metric} for {company} across all available years"),
    Template("num_trend",           RouteLabel.NUMERIC, "{metric} trend for {company}"),
    Template("num_coverage",        RouteLabel.NUMERIC, "How many years of {metric} data are there for {company}?"),
    Template("num_lowest",          RouteLabel.NUMERIC, "Which year had {company}'s lowest {metric}?"),
    Template("num_yoy",             RouteLabel.NUMERIC, "Year over year change in {metric} for {company}"),
    # Conjunction decoys: "and" must not predict HYBRID.
    Template("num_two_metrics",     RouteLabel.NUMERIC, "Plot {metric} and {metric2} for {company}",
             "easy", "conjunction decoy"),
    Template("num_and_years",       RouteLabel.NUMERIC, "Give me {company}'s {metric} for {year} and {year2}",
             "easy", "conjunction decoy"),
    # Contrastive: narrative-sounding subject, but a figure answers it.
    Template("num_rnd_expense",     RouteLabel.NUMERIC, "What was {company}'s {narrative_metric} expense in {year}?",
             "contrastive", "narrative-sounding subject, numeric answer"),
    Template("num_spend_on",        RouteLabel.NUMERIC, "How much did {company} spend on {narrative_metric} in {year}?",
             "contrastive", "narrative-sounding subject, numeric answer"),
    Template("num_figure_only",     RouteLabel.NUMERIC, "Just the {metric} figure for {company}, {year}",
             "contrastive", "explicitly asks for the number only"),
    Template("num_ignore_commentary", RouteLabel.NUMERIC, "Skip the commentary and give me {company}'s {metric} for {year}",
             "contrastive", "mentions commentary while rejecting it"),
    Template("num_risk_word_decoy", RouteLabel.NUMERIC, "What was {company}'s {metric} in the year it disclosed {risk_topic}?",
             "contrastive", "risk vocabulary present, answer is still a figure"),
    Template("num_quantify_narrative", RouteLabel.NUMERIC, "Quantify {company}'s {narrative_metric} over {year} to {year2}",
             "contrastive", "narrative noun, quantitative request"),
    # Added 2026-11-02. This cell had 6 templates against TEXTUAL/easy's 20, so
    # the balanced split could put only ~9 numeric/contrastive examples in dev
    # and no paired test on that cell could resolve anything. These extend the
    # three strategies already here rather than rewording them: narrative
    # subject with a figure answer, explicit rejection of prose, and narrative
    # vocabulary as a decoy. Every one is NUMERIC by the labels.py rule --
    # reported figures alone answer it, with no narrative needed.
    Template("num_put_a_number",     RouteLabel.NUMERIC, "Put a number on {company}'s {narrative_metric} for {year}",
             "contrastive", "narrative subject, explicitly asks for a figure"),
    Template("num_how_large",        RouteLabel.NUMERIC, "How large was {company}'s {narrative_metric} line in {year}?",
             "contrastive", "narrative subject, magnitude question"),
    Template("num_narrative_higher", RouteLabel.NUMERIC, "Was {company}'s {narrative_metric} higher in {year} or {year2}?",
             "contrastive", "narrative subject, comparison of two figures"),
    Template("num_narrative_rank",   RouteLabel.NUMERIC, "Which company spent most on {narrative_metric} in {year}?",
             "contrastive", "narrative subject, cross-company ranking"),
    Template("num_tabulate_narrative", RouteLabel.NUMERIC, "Tabulate {company}'s {narrative_metric} by year",
             "contrastive", "narrative subject, series request"),
    Template("num_set_aside",        RouteLabel.NUMERIC, "Set aside what management says. What was {company}'s {metric} in {year}?",
             "contrastive", "two sentences, explicitly rejects the narrative"),
    Template("num_strip_narrative",  RouteLabel.NUMERIC, "Strip out the discussion and give me {company}'s {metric} for {year}",
             "contrastive", "explicitly rejects the narrative"),
    Template("num_discusses_decoy",  RouteLabel.NUMERIC, "{company} discusses {risk_topic} at length. What was its {metric} that year?",
             "contrastive", "two sentences, risk vocabulary as decoy, figure answer"),
    Template("num_despite_risk",     RouteLabel.NUMERIC, "Despite its {risk_topic} disclosure, what {metric} did {company} report in {year}?",
             "contrastive", "risk vocabulary in a subordinate clause, figure answer"),
    Template("num_narrative_growth", RouteLabel.NUMERIC, "What was the growth in {company}'s {narrative_metric} from {year} to {year2}?",
             "contrastive", "narrative subject, derived figure"),
)

# -- TEXTUAL ----------------------------------------------------------------
# Answer is prose from Risk Factors or MD&A.
_TEXTUAL: tuple[Template, ...] = (
    Template("txt_risks_about",      RouteLabel.TEXTUAL, "What risks does {company} cite about {risk_topic}?"),
    Template("txt_describe",         RouteLabel.TEXTUAL, "How does {company} describe its {narrative_subject}?"),
    Template("txt_summarize_risks",  RouteLabel.TEXTUAL, "Summarize {company}'s main risk factors"),
    Template("txt_say_about",        RouteLabel.TEXTUAL, "What does {company} say about {risk_topic}?"),
    Template("txt_concerns",         RouteLabel.TEXTUAL, "What concerns does {company} raise regarding {risk_topic}?"),
    Template("txt_position",         RouteLabel.TEXTUAL, "Explain {company}'s stated position on {risk_topic}"),
    Template("txt_mgmt_drivers",     RouteLabel.TEXTUAL, "According to management, what drives {company}'s business?"),
    Template("txt_threats",          RouteLabel.TEXTUAL, "What does {company} list as its competitive threats?"),
    Template("txt_characterize",     RouteLabel.TEXTUAL, "How does {company} characterize {risk_topic} in its filings?"),
    Template("txt_terse",            RouteLabel.TEXTUAL, "{company} risk factors {risk_topic}"),
    Template("txt_language",         RouteLabel.TEXTUAL, "What language does {company} use around {risk_topic}?"),
    Template("txt_mentions",         RouteLabel.TEXTUAL, "Does {company} mention {risk_topic} in its disclosures?"),
    Template("txt_outlook_words",    RouteLabel.TEXTUAL, "In its own words, what is {company}'s outlook on {risk_topic}?"),
    Template("txt_mitigation",       RouteLabel.TEXTUAL, "How does {company} say it mitigates {risk_topic}?"),
    Template("txt_changed_language", RouteLabel.TEXTUAL, "Has {company}'s disclosure language on {risk_topic} changed?"),
    # Conjunction decoys.
    Template("txt_two_topics",       RouteLabel.TEXTUAL, "What does {company} say about {risk_topic} and {risk_topic2}?",
             "easy", "conjunction decoy"),
    Template("txt_and_describe",     RouteLabel.TEXTUAL, "Describe {company}'s {narrative_subject} and its stated priorities",
             "easy", "conjunction decoy"),
    Template("txt_and_respond",      RouteLabel.TEXTUAL, "What does {company} say about {risk_topic} and how it responds?",
             "easy", "conjunction decoy"),
    Template("txt_and_summarize_two", RouteLabel.TEXTUAL, "Summarize {company}'s {narrative_subject} and {risk_topic} disclosures",
             "easy", "conjunction decoy"),
    Template("txt_and_mitigations",  RouteLabel.TEXTUAL, "Explain {company}'s view on {risk_topic} and its stated mitigations",
             "easy", "conjunction decoy"),
    # Contrastive: metric vocabulary present, but the answer is prose.
    Template("txt_risks_to_metric",  RouteLabel.TEXTUAL, "What does {company} identify as risks to its {metric}?",
             "contrastive", "metric word present, prose answer"),
    Template("txt_concentration",    RouteLabel.TEXTUAL, "Does {company} discuss {metric} concentration?",
             "contrastive", "metric word present, prose answer"),
    Template("txt_warn_affect",      RouteLabel.TEXTUAL, "What does {company} warn could affect its {metric}?",
             "contrastive", "metric word present, prose answer"),
    Template("txt_no_figures",       RouteLabel.TEXTUAL, "Without quoting any figures, how does {company} frame its {metric} performance?",
             "contrastive", "explicitly excludes the numeric source"),
    Template("txt_qualitative",      RouteLabel.TEXTUAL, "Qualitatively, what does {company} attribute its {metric} position to?",
             "contrastive", "metric word, qualitative request"),
    Template("txt_year_language",    RouteLabel.TEXTUAL, "In {year}, what did {company} say about {risk_topic}?",
             "contrastive", "year present, answer is prose"),
    # Added 2026-11-02, same reason as the NUMERIC block above: 6 templates was
    # too few to measure this cell. Extends the existing strategies -- metric
    # vocabulary with a prose answer, explicit rejection of figures, and a year
    # as a decoy.
    #
    # These are deliberately kept clear of HYBRID. The labels.py test is what
    # evidence answers the question, and each of these is answered entirely by
    # what the filing SAYS: none requires reading a figure to answer, only to
    # have motivated the question. Anything that needs the number as well as the
    # prose (why a metric moved, whether a claim is borne out) is HYBRID and
    # belongs in that block, which is why "explain the volatility in {metric}"
    # is NOT here.
    Template("txt_why_risk_factor",  RouteLabel.TEXTUAL, "Why does {company} consider {metric} a risk factor?",
             "contrastive", "metric word present, reasons are prose"),
    Template("txt_caveats",          RouteLabel.TEXTUAL, "What caveats does {company} attach to its {metric} outlook?",
             "contrastive", "metric word present, prose answer"),
    Template("txt_characterize_drivers", RouteLabel.TEXTUAL, "How does {company} characterize the drivers of its {metric}?",
             "contrastive", "metric word present, prose answer"),
    Template("txt_what_language",    RouteLabel.TEXTUAL, "What language does {company} use when discussing {metric} pressure?",
             "contrastive", "metric word present, asks about wording"),
    Template("txt_seasonality",      RouteLabel.TEXTUAL, "What does {company} management say about {metric} seasonality?",
             "contrastive", "metric word present, prose answer"),
    Template("txt_stated_position",  RouteLabel.TEXTUAL, "Ignore the numbers. What is {company}'s stated position on {metric}?",
             "contrastive", "two sentences, explicitly rejects the figures"),
    Template("txt_without_figures",  RouteLabel.TEXTUAL, "Describe {company}'s {metric} strategy without citing figures",
             "contrastive", "explicitly rejects the figures"),
    Template("txt_risk_section",     RouteLabel.TEXTUAL, "{company} mentions {metric} in its risk factors. Summarize that discussion.",
             "contrastive", "two sentences, metric word, prose answer"),
    Template("txt_year_subject",     RouteLabel.TEXTUAL, "In {year}, how did {company} describe its {narrative_subject}?",
             "contrastive", "year present, answer is prose"),
    Template("txt_manages_exposure", RouteLabel.TEXTUAL, "How does {company} say it manages {risk_topic} exposure in {year}?",
             "contrastive", "year present, mitigation language is prose"),
)

# -- HYBRID -----------------------------------------------------------------
# Needs a figure AND the narrative; neither half alone answers it.
_HYBRID: tuple[Template, ...] = (
    Template("hyb_trend_explain",    RouteLabel.HYBRID, "Show {company}'s {metric} trend and explain what management attributed it to"),
    Template("hyb_decline_flag",     RouteLabel.HYBRID, "Did {company}'s {metric} decline in any year it flagged {risk_topic}?"),
    Template("hyb_plot_summarize",   RouteLabel.HYBRID, "Plot {metric} for {company} and summarize the related risk disclosures"),
    Template("hyb_changed_say",      RouteLabel.HYBRID, "{company}'s {metric} changed between {year} and {year2}; what did they say about it?"),
    Template("hyb_compare_describe", RouteLabel.HYBRID, "Compare {company}'s {metric} growth with how it describes {risk_topic}"),
    Template("hyb_chart_match",      RouteLabel.HYBRID, "Chart {metric} for {company} and tell me whether the narrative matches the numbers"),
    Template("hyb_lineup",           RouteLabel.HYBRID, "How does {company}'s reported {metric} line up with its claims about {risk_topic}?"),
    Template("hyb_history_commentary", RouteLabel.HYBRID, "Give me {company}'s {metric} history alongside management's commentary"),
    # Contrastive: no conjunction, so "and" cannot be the cue.
    Template("hyb_was_right",        RouteLabel.HYBRID, "Was {company} right to warn about {risk_topic}, given its {metric}?",
             "contrastive", "no conjunction"),
    Template("hyb_bear_out",         RouteLabel.HYBRID, "{company} calls {risk_topic} a threat. Do the {metric} figures bear that out?",
             "contrastive", "no conjunction, two sentences"),
    Template("hyb_verify",           RouteLabel.HYBRID, "Verify {company}'s {risk_topic} disclosure against its {metric}.",
             "contrastive", "no conjunction, imperative"),
    Template("hyb_coincide",         RouteLabel.HYBRID, "Which years did {company}'s stated {risk_topic} concern coincide with falling {metric}?",
             "contrastive", "no conjunction"),
    Template("hyb_support",          RouteLabel.HYBRID, "Does {company}'s {metric} support what it claims about {risk_topic}?",
             "contrastive", "no conjunction"),
    Template("hyb_credible",         RouteLabel.HYBRID, "Is {company}'s {risk_topic} warning credible against the {metric} it reported in {year}?",
             "contrastive", "no conjunction"),
    Template("hyb_reconcile",        RouteLabel.HYBRID, "Reconcile {company}'s {metric} for {year} with its {narrative_subject} narrative",
             "contrastive", "no conjunction, imperative"),
    Template("hyb_why_number",       RouteLabel.HYBRID, "Why did {company}'s {metric} move the way it did in {year}?",
             "contrastive", "needs the figure to know the move, prose for the cause"),
    Template("hyb_walk_through",     RouteLabel.HYBRID, "Walk me through {company}'s {metric} for {year}, including why it landed there",
             "contrastive", "no conjunction"),
    Template("hyb_explain_it",       RouteLabel.HYBRID, "{company} reported {metric} in {year}. Explain it.",
             "contrastive", "no conjunction, two sentences"),
    Template("hyb_in_context",       RouteLabel.HYBRID, "Put {company}'s {metric} in context using its {narrative_subject} disclosure",
             "contrastive", "no conjunction"),
    Template("hyb_assess_consistent", RouteLabel.HYBRID, "Assess whether {company}'s {risk_topic} disclosure is consistent with its {metric}",
             "contrastive", "no conjunction"),
    Template("hyb_story_behind",     RouteLabel.HYBRID, "Tell the story behind {company}'s {metric} between {year} and {year2}",
             "easy", "conjunction present but between years, not clauses"),
    Template("hyb_interpret_using",  RouteLabel.HYBRID, "Interpret {company}'s {metric} using what management says about {risk_topic}",
             "contrastive", "no conjunction"),
)

TEMPLATES: tuple[Template, ...] = _NUMERIC + _TEXTUAL + _HYBRID


def _assert_unique_template_ids() -> None:
    """Fail at import if two templates share an id.

    Not cosmetic. template_disjoint splitting groups by ``template_id``, so one
    id spanning two templates makes them a single holdout unit. When those two
    sit in different (label, difficulty) cells -- which is exactly what happened
    when txt_characterize and txt_mitigation were each defined twice, once easy
    and once contrastive -- holding out the easy one drags the contrastive one
    into dev along with it, silently corrupting the cell balance that
    template_disjoint_balanced_split exists to guarantee.

    The only previous signal was summarize() reporting templates_used (91) below
    templates_available (93), which nothing checked.
    """
    from collections import Counter

    counts = Counter(t.id for t in TEMPLATES)
    duplicates = {tid: n for tid, n in counts.items() if n > 1}
    if duplicates:
        detail = "; ".join(
            f"{tid} x{n}: "
            + " | ".join(
                f"[{t.label.value}/{t.difficulty}] {t.pattern}"
                for t in TEMPLATES if t.id == tid
            )
            for tid, n in sorted(duplicates.items())
        )
        raise AssertionError(f"duplicate template ids -- {detail}")


_assert_unique_template_ids()

TEMPLATES_BY_LABEL: dict[RouteLabel, tuple[Template, ...]] = {
    RouteLabel.NUMERIC: _NUMERIC,
    RouteLabel.TEXTUAL: _TEXTUAL,
    RouteLabel.HYBRID: _HYBRID,
}


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


@dataclass
class Example:
    question: str
    label: str
    template_id: str
    difficulty: str
    source: str = "template"
    #: Populated only for the hand-written test set.
    gold_answer: str | None = None
    notes: str = ""
    meta: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class _Filler:
    """Draws slot values, keeping ``{company2}`` distinct from ``{company}`` and
    ``{year2}`` strictly after ``{year}`` so generated questions are coherent."""

    def __init__(self, vocab: Vocabulary, rng: random.Random):
        self.v = vocab
        self.rng = rng

    def values(self) -> dict[str, object]:
        company, company2 = self.rng.sample(list(self.v.companies), 2)
        metric, metric2 = self.rng.sample(list(self.v.metrics), 2)
        topic, topic2 = self.rng.sample(list(self.v.risk_topics), 2)
        years = sorted(self.rng.sample(list(self.v.years), 2))
        return {
            "company": company,
            "company2": company2,
            "metric": metric,
            "metric2": metric2,
            "narrative_metric": self.rng.choice(list(self.v.narrative_metrics)),
            "risk_topic": topic,
            "risk_topic2": topic2,
            "narrative_subject": self.rng.choice(list(self.v.narrative_subjects)),
            "year": years[0],
            "year2": years[1],
            "n": self.rng.choice([3, 4, 5, 6]),
        }


def generate(
    n_per_class: int = 200,
    *,
    vocab: Vocabulary | None = None,
    seed: int = 0,
    max_attempts_factor: int = 60,
    templates: Sequence[Template] | None = None,
) -> list[Example]:
    """Generate a balanced, deterministic training set.

    Templates are cycled rather than sampled, so every template contributes
    roughly equally and no template dominates by luck. Exact duplicates are
    rejected: with a few thousand slot combinations per template the collision
    rate is low, but a duplicated question appearing in both train and dev would
    inflate dev accuracy.

    Raises if a class cannot be filled, rather than silently returning an
    unbalanced set.

    ``templates`` overrides the module-level corpus. It exists so a probe can
    run on its own purpose-built template set WITHOUT changing the main corpus
    and therefore its fingerprint: adding probe templates to TEMPLATES would
    invalidate every existing record for a question the probe alone cares about.
    Default None uses TEMPLATES, so every existing caller is unaffected.
    """
    vocab = vocab or Vocabulary.default()
    rng = random.Random(seed)
    filler = _Filler(vocab, rng)
    out: list[Example] = []

    if templates is None:
        by_label = TEMPLATES_BY_LABEL
    else:
        by_label = defaultdict(tuple)
        grouped: dict[RouteLabel, list[Template]] = defaultdict(list)
        for tpl in templates:
            grouped[tpl.label].append(tpl)
        by_label = {lab: tuple(rows) for lab, rows in grouped.items()}

    for label in LABEL_ORDER:
        if label not in by_label:
            raise ValueError(
                f"no templates for label {label.value!r}; a probe template set "
                f"must cover every label in LABEL_ORDER"
            )
        templates_for_label = list(by_label[label])
        rng.shuffle(templates_for_label)
        seen: set[str] = set()
        made = 0
        attempts = 0
        limit = n_per_class * max_attempts_factor
        while made < n_per_class and attempts < limit:
            attempts += 1
            tpl = templates_for_label[made % len(templates_for_label)]
            question = tpl.pattern.format(**filler.values())
            key = question.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(
                Example(
                    question=question,
                    label=label.value,
                    template_id=tpl.id,
                    difficulty=tpl.difficulty,
                    notes=tpl.note,
                )
            )
            made += 1
        if made < n_per_class:
            raise RuntimeError(
                f"only generated {made}/{n_per_class} unique {label.value} examples "
                f"after {attempts} attempts; widen the vocabulary or add templates"
            )

    rng.shuffle(out)
    return out


def write_jsonl(examples: list[Example], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(ex.to_json() + "\n")
    return path


def read_jsonl(path: str | Path) -> list[Example]:
    out: list[Example] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(Example(**json.loads(line)))
    return out


def summarize(examples: list[Example]) -> dict:
    """Counts used by the dataset-health check and the results doc."""
    return {
        "total": len(examples),
        "by_label": dict(Counter(e.label for e in examples)),
        "by_difficulty": dict(Counter(e.difficulty for e in examples)),
        "by_label_difficulty": {
            f"{lab}/{dif}": c
            for (lab, dif), c in Counter((e.label, e.difficulty) for e in examples).items()
        },
        "unique_questions": len({e.question.lower() for e in examples}),
        "templates_used": len({e.template_id for e in examples}),
        "templates_available": len(TEMPLATES),
    }


def corpus_fingerprint(vocab: Vocabulary | None = None) -> dict:
    """Content hash of everything that determines the generated corpus.

    WHY THIS EXISTS. Accuracy numbers from different corpora are not comparable,
    and nothing else in a run record says which corpus produced them.
    ``index.csv`` carries arm, layer, split, n_train and seed -- all of the model
    configuration and none of the data. So adding a single template silently
    makes every earlier record incomparable with every later one, while the rows
    continue to sit in the same table looking like a sequence of results.

    That is the same failure as the template-disjoint split defect but harder to
    notice: a split at least appears as a column. This is recorded into every run
    record, written into ``index.csv``, and enforced by ``scripts/compare.py``,
    which refuses to pair rows from different corpora.

    The hash covers the template set (ids, labels, patterns, difficulties) and
    the slot vocabulary, because together those two determine the generated
    questions for a given seed and ``n_per_class``. Those two are hashed
    separately as well as jointly, so a mismatch report can say which one moved.

    ``vocab=None`` fingerprints ``Vocabulary.default()``. Pass the vocabulary
    actually used -- ``Vocabulary.from_db`` output changes as filings are
    ingested, which changes the questions, which changes the numbers.
    """
    vocab = vocab or Vocabulary.default()

    # RouteLabel is a str Enum, so .value gives "numeric" rather than
    # "RouteLabel.NUMERIC". Using .value keeps the cell keys identical to the
    # ones summarize() produces, so the two can be read side by side.
    def label_of(t: Template) -> str:
        return getattr(t.label, "value", str(t.label))

    # Sort so the hash is order-independent: reordering the template tuples in
    # the source must not read as a different corpus.
    template_rows = sorted(
        (t.id, label_of(t), t.pattern, t.difficulty) for t in TEMPLATES
    )
    template_blob = json.dumps(template_rows, sort_keys=True, separators=(",", ":"))
    template_hash = hashlib.sha256(template_blob.encode()).hexdigest()[:12]

    vocab_blob = json.dumps(
        {f.name: list(getattr(vocab, f.name)) for f in fields(vocab)},
        sort_keys=True, separators=(",", ":"),
    )
    vocab_hash = hashlib.sha256(vocab_blob.encode()).hexdigest()[:12]

    combined = hashlib.sha256(f"{template_hash}:{vocab_hash}".encode()).hexdigest()[:12]

    cells = Counter((label_of(t), t.difficulty) for t in TEMPLATES)
    return {
        "corpus": combined,
        "templates": template_hash,
        "vocab": vocab_hash,
        "n_templates": len(TEMPLATES),
        "template_cells": {f"{lab}/{dif}": n for (lab, dif), n in sorted(cells.items())},
    }

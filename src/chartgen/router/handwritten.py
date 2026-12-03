"""Hand-written routing questions, and the frame/free contrast they encode.

Why this exists
---------------
``findings/003`` established that the generated corpus carries its label in the
*syntactic frame* rather than the content: a TF-IDF control solves roughly 96%
of "contrastive" questions, and quadrupling the content vocabulary did not dent
it, because a bag of words was never using content words.

The consequence for evaluation is specific. If hand-written questions are also
phrased in the templates' frames, they inherit the same leak and measure the
same thing. So every question here is tagged with how it is phrased:

``frame``   deliberately built on one of the generator's own opening frames,
            each modelled on a named template id. Routing these well shows the
            head learned the training distribution.
``free``    phrased the way someone actually asks, and -- this is the part that
            matters -- built on **openings shared across all three labels**, so
            the opening cannot leak the answer. "Looking at Apple's 2024 10-K,
            ..." begins a numeric, a textual and a hybrid question here. A model
            that routes by opening is at chance on these by construction.

Size, and why it changed
------------------------
This set was 36 questions, 6 per cell. ``findings/006`` could state its
aggregate findings from that, because those pool 18 questions per phrasing, but
said plainly that the per-cell numbers rested on six questions each and should
be read as indicating where to look rather than as estimates. ``findings/008``
then leaned on exactly those per-cell numbers to describe the decoder's
behaviour by route class, which is more weight than six questions can carry.

So it is now **150 questions, 25 per cell**, with **25 shared openings** in the
free half instead of 6. Everything the smaller set claimed can be rechecked at a
size where the per-cell claims stand on their own.

Reading the results
-------------------
The gap between ``frame`` and ``free`` accuracy is the quantity of interest: it
estimates how much of the reported router performance is the frame and how much
is the question. The confidence gap matters separately, because the pipeline
abstains below ``clarify_threshold``; a route that is correct but under the
threshold still produces a clarifying question rather than an answer.

Gold labels are the author's, assigned by what the question *needs*: figures
only (numeric), filing prose only (textual), or both to be answerable (hybrid).
They are judgment, not ground truth, and ``DISPUTABLE`` names the ones most
open to argument rather than leaving a reader to find them.

Two balances beyond the opening
-------------------------------
**Company names.** Every company appears under at least two labels and most
under all three, so a company name carries no label information either. Checked
by ``design_summary``.

**Metric names.** A first draft of the free half had metric words appearing
almost only in numeric and hybrid questions, because natural textual questions
tend to name a *topic* rather than a figure. That would have made the free half
skip the hardest case the generator deliberately builds: a metric word whose
answer is still prose. Five textual free questions therefore name a metric
("what threatens its cloud revenue", "pressure on its margins", "in words not
numbers"), so the contrastive case is tested in natural phrasing and not only
in the template frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Phrasing = Literal["frame", "free"]


@dataclass(frozen=True)
class HandQuestion:
    question: str
    label: str
    phrasing: Phrasing
    #: For ``frame`` questions, the template id the phrasing is modelled on.
    #: For ``free`` questions, the shared opening group it belongs to.
    origin: str


#: Openings reused across all three labels, so the opening carries no label
#: information. Each appears exactly once per label below, which
#: ``design_summary`` asserts.
SHARED_OPENINGS: tuple[str, ...] = (
    "looking_at",     # "Looking at Apple's 2024 10-K, ..."
    "for_company",    # "For Apple, ..."
    "i_want",         # "I want to know ..."
    "can_you",        # "Can you tell me ..."
    "whats_the",      # "What's the ..."
    "about",          # "About Apple: ..."
    "help_me",        # "Help me understand ..."
    "im_trying",      # "I'm trying to figure out ..."
    "quick",          # "Quick question, ..."
    "in_their",       # "In their latest filing, ..."
    "walk_me",        # "Walk me through ..."
    "give_me",        # "Give me ..."
    "so_for",         # "So for Microsoft, ..."
    "anything",       # "Anything in there about ..."
    "based_on",       # "Based on the filing, ..."
    "do_they",        # "Do they ..."
    "id_like",        # "I'd like ..."
    "pull_up",        # "Pull up ..."
    "tell_me",        # "Tell me ..."
    "whats_going",    # "What's going on with ..."
    "curious",        # "Curious about ..."
    "according_to",   # "According to their 10-K, ..."
    "not_sure",       # "Not sure if this is in there, but ..."
    "between",        # "Between 2022 and 2026, ..."
    "one_more",       # "One more thing, ..."
)

#: Gold labels an informed reader could reasonably dispute, named here rather
#: than left to be discovered. Relabelling any one of these moves a cell by
#: 1/25 on the seeds where it was wrong, which does not touch an aggregate
#: finding, and saying so is cheaper than defending every item.
DISPUTABLE: tuple[str, ...] = (
    # Mentions a metric, but the answer is prose. The contrastive design point,
    # and the item most likely to be called hybrid instead.
    "What does Nvidia identify as risks to its revenue?",
    # "Treats as a real threat" is about framing, but judging it arguably needs
    # the spending figures too.
    "I want to know whether Microsoft treats AI competition as a real threat.",
    # Phrased as an existence question, which could be read as textual.
    "Do they report AMD's long term debt anywhere, and what is it?",
    # Asks what a position is attributed to, which brushes against hybrid.
    "Qualitatively, what does Meta attribute its revenue position to?",
    # A question about data coverage rather than about a figure or the prose.
    "How many years of revenue data are there for Qualcomm?",
)


# ---------------------------------------------------------------------------
# NUMERIC
# ---------------------------------------------------------------------------
_NUMERIC_FRAME = (
    ("What was Apple's revenue in 2024?", "num_basic_year"),
    ("Show Microsoft gross profit from 2022 to 2026", "num_range"),
    ("Plot operating income for Nvidia over the last 5 years", "num_last_n"),
    ("How much net income did Amazon report in 2025?", "num_howmuch"),
    ("Compare revenue between Apple and Microsoft in 2024", "num_compare_two"),
    ("Which company had the highest gross profit in 2025?", "num_highest"),
    ("What is Nvidia's revenue growth rate from 2022 to 2026?", "num_growth"),
    ("Rank companies by total assets for fiscal 2025", "num_rank"),
    ("Broadcom operating income 2025", "num_terse"),
    ("Give me a bar chart of net income by company for 2024", "num_barchart"),
    ("Did Oracle's revenue increase between 2024 and 2026?", "num_increase"),
    ("What is the average gross profit across all companies in 2025?", "num_average"),
    ("Total capital expenditure for Texas Instruments across all available years",
     "num_total_all"),
    ("Operating cash flow trend for Cisco", "num_trend"),
    ("How many years of revenue data are there for Qualcomm?", "num_coverage"),
    ("Which year had Intel's lowest operating income?", "num_lowest"),
    ("Year over year change in net income for Alphabet", "num_yoy"),
    ("Plot revenue and gross profit for Netflix", "num_two_metrics"),
    ("Give me Adobe's earnings per share for 2024 and 2026", "num_and_years"),
    ("What was Meta's research and development expense in 2025?", "num_rnd_expense"),
    ("How much did Salesforce spend on research and development in 2024?",
     "num_spend_on"),
    ("Just the stockholders equity figure for AMD, 2025", "num_figure_only"),
    ("What was Nvidia's revenue in the year it disclosed export controls?",
     "num_risk_word_decoy"),
    ("Put a number on Apple's stock based compensation for 2026", "num_put_a_number"),
    ("Was Microsoft's research and development higher in 2024 or 2026?",
     "num_narrative_higher"),
)

_NUMERIC_FREE = (
    ("Looking at Apple's 2024 10-K, what did the top line come to?", "looking_at"),
    ("For Apple, I just need the gross profit numbers year by year.", "for_company"),
    ("I want to know how Microsoft's capital expenditure moved since 2022.", "i_want"),
    ("Can you tell me which year Nvidia's operating income was highest?", "can_you"),
    ("What's the difference between Amazon's 2024 and 2025 total assets?", "whats_the"),
    ("About Apple: give me the five year figures, nothing else.", "about"),
    ("Help me understand how much Adobe's R&D line grew between 2022 and 2026.",
     "help_me"),
    ("I'm trying to figure out what Broadcom's net income was last year.", "im_trying"),
    ("Quick question, what was Oracle's operating cash flow in 2025?", "quick"),
    ("In their latest filing, what did Cisco report for gross profit?", "in_their"),
    ("Walk me through Qualcomm's revenue by year.", "walk_me"),
    ("Give me Texas Instruments' capital expenditure for the last four years.",
     "give_me"),
    ("So for Microsoft, what's the total R&D across the years you have?", "so_for"),
    ("Anything in there about Meta's stock based compensation figures?", "anything"),
    ("Based on the filing, what was Netflix's cost of revenue in 2025?", "based_on"),
    ("Do they report AMD's long term debt anywhere, and what is it?", "do_they"),
    ("I'd like Alphabet's earnings per share for each year.", "id_like"),
    ("Pull up Intel's total liabilities by year.", "pull_up"),
    ("Tell me Salesforce's operating income in 2026.", "tell_me"),
    ("What's going on with Apple's cash and equivalents over time?", "whats_going"),
    ("Curious about Nvidia's gross profit trend.", "curious"),
    ("According to their 10-K, what was Amazon's operating cash flow in 2024?",
     "according_to"),
    ("Not sure if this is in there, but what was Cisco's stockholders equity in 2026?",
     "not_sure"),
    ("Between 2022 and 2026, how did Microsoft's net income change?", "between"),
    ("One more thing, what was Adobe's revenue in 2024?", "one_more"),
)


# ---------------------------------------------------------------------------
# TEXTUAL
# ---------------------------------------------------------------------------
_TEXTUAL_FRAME = (
    ("What risks does Apple cite about supply chain disruption?", "txt_risks_about"),
    ("How does Microsoft describe its competitive position?", "txt_describe"),
    ("Summarize Nvidia's main risk factors", "txt_summarize_risks"),
    ("What does Amazon say about labour relations?", "txt_say_about"),
    ("What concerns does Alphabet raise regarding antitrust enforcement?",
     "txt_concerns"),
    ("Explain Meta's stated position on data privacy regulation", "txt_position"),
    ("According to management, what drives Broadcom's business?", "txt_mgmt_drivers"),
    ("What does Oracle list as its competitive threats?", "txt_threats"),
    ("How does Cisco characterize trade policy in its filings?", "txt_characterize"),
    ("Qualcomm risk factors licensing disputes", "txt_terse"),
    ("What language does Netflix use around content costs?", "txt_language"),
    ("Does Adobe mention AI competition in its disclosures?", "txt_mentions"),
    ("In its own words, what is Intel's outlook on manufacturing capacity?",
     "txt_outlook_words"),
    ("How does AMD say it mitigates foundry dependence?", "txt_mitigation"),
    ("Has Salesforce's disclosure language on customer churn changed?",
     "txt_changed_language"),
    ("What does Texas Instruments say about tariffs and export controls?",
     "txt_two_topics"),
    ("Describe Apple's supply chain and its stated priorities", "txt_and_describe"),
    ("What does Nvidia identify as risks to its revenue?", "txt_risks_to_metric"),
    ("What does Microsoft warn could affect its operating income?",
     "txt_warn_affect"),
    ("Without quoting any figures, how does Amazon frame its margin performance?",
     "txt_no_figures"),
    ("Qualitatively, what does Meta attribute its revenue position to?",
     "txt_qualitative"),
    ("What caveats does Broadcom attach to its revenue outlook?", "txt_caveats"),
    ("What does Netflix management say about revenue seasonality?", "txt_seasonality"),
    ("Ignore the numbers. What is Oracle's stated position on cloud revenue?",
     "txt_stated_position"),
    ("Apple mentions revenue concentration in its risk factors. Summarize that "
     "discussion.", "txt_risk_section"),
)

_TEXTUAL_FREE = (
    ("Looking at Apple's 2024 10-K, how worried do they sound about tariffs?",
     "looking_at"),
    ("For Apple, what's the wording they use around manufacturing concentration?",
     "for_company"),
    ("I want to know whether Microsoft treats AI competition as a real threat.",
     "i_want"),
    ("Can you tell me what Nvidia warns could go wrong with demand?", "can_you"),
    ("What's the gist of Amazon's commentary on labour relations?", "whats_the"),
    ("About Apple: read me the part where they hedge on China.", "about"),
    ("Help me understand how Adobe frames the shift to subscriptions.", "help_me"),
    ("I'm trying to figure out how Broadcom talks about customer concentration.",
     "im_trying"),
    ("Quick question, does Oracle say anything about what threatens its cloud "
     "revenue?", "quick"),
    ("In their latest filing, how does Cisco describe the pressure on its "
     "margins?", "in_their"),
    ("Walk me through what Qualcomm says about licensing disputes.", "walk_me"),
    ("Give me the part where Texas Instruments discusses factory investment.",
     "give_me"),
    ("So for Microsoft, what does it list as its biggest competitive threats?",
     "so_for"),
    ("Anything in there about how Meta describes regulatory pressure?", "anything"),
    ("Based on the filing, how does Netflix talk about content cost pressure?",
     "based_on"),
    ("Do they say anything about what could hurt AMD's gross margin?", "do_they"),
    ("I'd like Alphabet's own description of antitrust exposure.", "id_like"),
    ("Pull up what Intel says about manufacturing capacity.", "pull_up"),
    ("Tell me how Salesforce characterizes customer churn.", "tell_me"),
    ("What's going on with Apple's language on supplier working conditions?",
     "whats_going"),
    ("Curious about how Nvidia explains its margin strength, in words not "
     "numbers.", "curious"),
    ("According to their 10-K, what does Amazon say about fulfilment capacity?",
     "according_to"),
    ("Not sure if this is in there, but does Cisco discuss supply constraints?",
     "not_sure"),
    ("Between 2022 and 2026, did Microsoft's cybersecurity language change?",
     "between"),
    ("One more thing, what does Adobe say about AI competition?", "one_more"),
)


# ---------------------------------------------------------------------------
# HYBRID
# ---------------------------------------------------------------------------
_HYBRID_FRAME = (
    ("Show Apple's revenue trend and explain what management attributed it to",
     "hyb_trend_explain"),
    ("Did Intel's operating income decline in any year it flagged manufacturing "
     "capacity?", "hyb_decline_flag"),
    ("Plot gross profit for Microsoft and summarize the related risk disclosures",
     "hyb_plot_summarize"),
    ("Nvidia's revenue changed between 2022 and 2026; what did they say about it?",
     "hyb_changed_say"),
    ("Compare Apple's revenue growth with how it describes supply chain disruption",
     "hyb_compare_describe"),
    ("Chart operating income for Nvidia and tell me whether the narrative matches "
     "the numbers", "hyb_chart_match"),
    ("How does Amazon's reported operating cash flow line up with its claims about "
     "fulfilment capacity?", "hyb_lineup"),
    ("Give me Amazon's revenue history alongside management's commentary",
     "hyb_history_commentary"),
    ("Was Qualcomm right to warn about licensing disputes, given its revenue?",
     "hyb_was_right"),
    ("Cisco calls tariffs a threat. Do the gross profit figures bear that out?",
     "hyb_bear_out"),
    ("Verify Meta's data privacy disclosure against its revenue.", "hyb_verify"),
    ("Which years did Oracle's stated cloud competition concern coincide with "
     "falling operating income?", "hyb_coincide"),
    ("Does Apple's revenue support what it claims about competitive pressure?",
     "hyb_support"),
    ("Is Netflix's content cost warning credible against the revenue it reported "
     "in 2025?", "hyb_credible"),
    ("Reconcile Adobe's revenue for 2025 with its subscription narrative",
     "hyb_reconcile"),
    ("Why did Broadcom's net income move the way it did in 2025?", "hyb_why_number"),
    ("Walk me through AMD's gross profit for 2025, including why it landed there",
     "hyb_walk_through"),
    ("Alphabet reported operating income in 2025. Explain it.", "hyb_explain_it"),
    ("Put Texas Instruments' capital expenditure in context using its factory "
     "investment disclosure", "hyb_in_context"),
    ("Assess whether Salesforce's customer churn disclosure is consistent with its "
     "revenue", "hyb_assess_consistent"),
    ("Tell the story behind Microsoft's net income between 2022 and 2026",
     "hyb_story_behind"),
    ("Interpret Nvidia's gross profit using what management says about export "
     "controls", "hyb_interpret_using"),
    # Three further instances of frames already listed, with different fills, to
    # reach 25. Flagged as reuses rather than presented as new frames.
    ("Show Intel's capital expenditure trend and explain what management "
     "attributed it to", "hyb_trend_explain"),
    ("Does Meta's operating income support what it claims about regulatory cost?",
     "hyb_support"),
    ("Why did Netflix's cost of revenue move the way it did in 2025?",
     "hyb_why_number"),
)

_HYBRID_FREE = (
    ("Looking at Apple's 2024 10-K, did the numbers actually back up the warnings?",
     "looking_at"),
    ("For Apple, put the revenue figures next to what they say drove them.",
     "for_company"),
    ("I want to know whether Microsoft's spending matches its talk about AI "
     "investment.", "i_want"),
    ("Can you tell me if Nvidia's results line up with the risks it flagged?",
     "can_you"),
    ("What's the story behind Amazon's margin figures, in their own account?",
     "whats_the"),
    ("About Apple: the numbers and the explanation together, please.", "about"),
    ("Help me understand Adobe's subscription revenue and what management credits "
     "it to.", "help_me"),
    ("I'm trying to figure out whether Broadcom's concentration worry shows up in "
     "its results.", "im_trying"),
    ("Quick question, is Oracle's cloud spending consistent with what it claims?",
     "quick"),
    ("In their latest filing, does Cisco's gross profit track what it says about "
     "tariffs?", "in_their"),
    ("Walk me through Qualcomm's revenue and the licensing risks behind it.",
     "walk_me"),
    ("Give me Texas Instruments' capex alongside its stated factory plans.",
     "give_me"),
    ("So for Microsoft, does its R&D spending match the threats it names?", "so_for"),
    ("Anything in there about Meta's costs and the regulation it blames them on?",
     "anything"),
    ("Based on the filing, do Netflix's content costs reflect the risk it "
     "describes?", "based_on"),
    ("Do they back up AMD's foundry concerns with the numbers?", "do_they"),
    ("I'd like Alphabet's earnings set against its antitrust disclosure.", "id_like"),
    ("Pull up Intel's capital spending and its capacity commentary.", "pull_up"),
    ("Tell me whether Salesforce's income reflects the churn it warns about.",
     "tell_me"),
    ("What's going on with Apple's cash position and what management says about it?",
     "whats_going"),
    ("Curious about Nvidia's gross profit and the export rules behind it.",
     "curious"),
    ("According to their 10-K, does Amazon's cash flow match its capacity story?",
     "according_to"),
    ("Not sure if this is in there, but did Cisco's equity move when it flagged "
     "supply constraints?", "not_sure"),
    ("Between 2022 and 2026, how did Microsoft's net income move and what did it "
     "blame?", "between"),
    ("One more thing, does Adobe's revenue support its AI positioning?", "one_more"),
)


def _build() -> tuple[HandQuestion, ...]:
    out: list[HandQuestion] = []
    for label, frame, free in (
        ("numeric", _NUMERIC_FRAME, _NUMERIC_FREE),
        ("textual", _TEXTUAL_FRAME, _TEXTUAL_FREE),
        ("hybrid", _HYBRID_FRAME, _HYBRID_FREE),
    ):
        for text, origin in frame:
            out.append(HandQuestion(text, label, "frame", origin))
        for text, origin in free:
            out.append(HandQuestion(text, label, "free", origin))
    return tuple(out)


QUESTIONS: tuple[HandQuestion, ...] = _build()


def questions(
    label: str | None = None,
    phrasing: Phrasing | None = None,
    split: str | None = None,
) -> list[HandQuestion]:
    """Filter the set. ``split`` is "dev", "test", or None/"all" for everything.

    Selection work must pass ``split="dev"`` and reported numbers must come from
    ``split="test"``. Passing None is correct only for describing the set, never
    for choosing a configuration and then reporting it.
    """
    out = list(QUESTIONS)
    if label is not None:
        out = [q for q in out if q.label == label]
    if phrasing is not None:
        out = [q for q in out if q.phrasing == phrasing]
    if split is not None and split != "all":
        if split not in ("dev", "test"):
            raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
        out = [q for q in out if SPLIT[q.question] == split]
    return out


def design_summary() -> dict[str, object]:
    """Cell counts and the balance checks the design depends on.

    The probe refuses to run when either balance fails, so the control cannot
    silently decay as questions are added. That mattered when this set went from
    36 to 150: the failure mode of hand-editing six parallel lists is an opening
    that appears twice for one label and not at all for another, which quietly
    reintroduces the leak the design exists to remove.
    """
    cells: dict[str, int] = {}
    for q in QUESTIONS:
        key = f"{q.label}/{q.phrasing}"
        cells[key] = cells.get(key, 0) + 1

    openings: dict[str, list[str]] = {}
    for q in QUESTIONS:
        if q.phrasing == "free":
            openings.setdefault(q.origin, []).append(q.label)

    duplicates = sorted(
        text for text in {q.question for q in QUESTIONS}
        if sum(1 for q in QUESTIONS if q.question == text) > 1
    )

    # A DISPUTABLE entry that is not in the set is a stale string, and a stale
    # string in the one list that documents the set's weak points is worse than
    # no list. Caught here rather than left to be noticed.
    texts = {q.question for q in QUESTIONS}
    stale = sorted(q for q in DISPUTABLE if q not in texts)

    # A company that only ever appears under one label would leak that label as
    # surely as an opening would.
    import re as _re

    companies = ("Apple", "Microsoft", "Nvidia", "Amazon", "Alphabet", "Meta",
                 "Broadcom", "Oracle", "Salesforce", "AMD", "Intel", "Cisco",
                 "Adobe", "Qualcomm", "Texas Instruments", "Netflix")
    by_company: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for q in QUESTIONS:
        for name in companies:
            if _re.search(rf"\b{_re.escape(name)}", q.question):
                by_company.setdefault(name, set()).add(q.label)
                counts[name] = counts.get(name, 0) + 1
                break
    single_label = sorted(
        name for name, labels in by_company.items()
        if len(labels) == 1 and counts.get(name, 0) > 1
    )

    metric_words = ("revenue", "gross profit", "net income", "operating income",
                    "margin", "research and development", "capital expenditure",
                    "cash", "earnings per share", "total assets", "equity")
    metric_by_label: dict[str, int] = {}
    for q in QUESTIONS:
        if any(w in q.question.lower() for w in metric_words):
            metric_by_label[q.label] = metric_by_label.get(q.label, 0) + 1

    return {
        "n": len(QUESTIONS),
        "cells": dict(sorted(cells.items())),
        "balanced": len(set(cells.values())) == 1,
        "n_shared_openings": len(openings),
        "openings_label_balanced": all(
            sorted(v) == ["hybrid", "numeric", "textual"] for v in openings.values()
        ),
        "openings_declared_match_used": sorted(openings) == sorted(SHARED_OPENINGS),
        "duplicate_questions": duplicates,
        "n_disputable": len(DISPUTABLE),
        "stale_disputable": stale,
        "companies_under_one_label": single_label,
        "questions_naming_a_metric_by_label": dict(sorted(metric_by_label.items())),
        "frame_templates_used": len(
            {q.origin for q in QUESTIONS if q.phrasing == "frame"}
        ),
    }

# ---------------------------------------------------------------------------
# dev / test split
# ---------------------------------------------------------------------------
#: Which half a question belongs to is decided ONCE, here, and never by a
#: caller. See ``split_assignment`` for why.
SPLIT_NAMES = ("dev", "test", "all")


def split_assignment() -> dict[str, str]:
    """Map every question to ``"dev"`` or ``"test"``, deterministically.

    WHY THIS EXISTS. The 2026-11-18 LoRA grid chose the best of six
    configurations on the same 150 questions it then reported, so its headline
    (+0.0496, p=0.035) was a maximum over six correlated tests and did not
    survive a correction for them. That is the identical mistake findings/008
    made with the layer sweep, one level up: selection and reporting on the same
    data. A configuration has to be chosen on questions the reported number
    never saw.

    WHY BY OPENING, NOT AT RANDOM. The free half's 25 openings each appear once
    per label, and the three questions sharing an opening are near-paraphrases
    of one another in structure. Splitting rows at random puts "Quick question,
    what was Oracle's operating cash flow in 2025?" in dev and "Quick question,
    does Oracle say anything about what threatens its cloud revenue?" in test,
    so the test half is contaminated by a form the selection has already seen.
    Assigning whole openings keeps all three together. The frame half is split
    the same way by template origin, for the same reason.

    Balance is preserved by construction: each opening contributes exactly one
    question per label, so alternating openings splits every label evenly.
    ``split_summary`` asserts it rather than trusting the argument.
    """
    out: dict[str, str] = {}

    # Free half: alternate whole openings in sorted order. Sorted, not shuffled,
    # so the split is stable across runs, machines and Python versions. A split
    # that moves between runs would make two reports incomparable.
    for i, opening in enumerate(sorted(SHARED_OPENINGS)):
        half = "dev" if i % 2 == 0 else "test"
        for q in QUESTIONS:
            if q.phrasing == "free" and q.origin == opening:
                out[q.question] = half

    # Frame half: alternate template origins within each label, so a label
    # cannot end up lopsided when one label has more distinct origins than
    # another (hybrid reuses three origins to reach 25).
    for label in ("numeric", "textual", "hybrid"):
        origins = sorted({
            q.origin for q in QUESTIONS
            if q.phrasing == "frame" and q.label == label
        })
        for i, origin in enumerate(origins):
            half = "dev" if i % 2 == 0 else "test"
            for q in QUESTIONS:
                if (q.phrasing == "frame" and q.label == label
                        and q.origin == origin):
                    out[q.question] = half

    missing = [q.question for q in QUESTIONS if q.question not in out]
    if missing:
        raise AssertionError(f"{len(missing)} questions unassigned: {missing[:3]}")
    return out


SPLIT = split_assignment()


def split_summary() -> dict[str, object]:
    """Per-cell counts on each side, and the checks the split depends on."""
    cells: dict[str, int] = {}
    for q in QUESTIONS:
        key = f"{SPLIT[q.question]}/{q.label}/{q.phrasing}"
        cells[key] = cells.get(key, 0) + 1

    # No opening may straddle the two halves, or the test side is contaminated
    # by a structure the selection already saw.
    straddling = []
    for opening in SHARED_OPENINGS:
        halves = {SPLIT[q.question] for q in QUESTIONS
                  if q.phrasing == "free" and q.origin == opening}
        if len(halves) > 1:
            straddling.append(opening)

    by_half: dict[str, int] = {}
    for q in QUESTIONS:
        by_half[SPLIT[q.question]] = by_half.get(SPLIT[q.question], 0) + 1

    # Each label must be within one question of balanced on each side. Exact
    # equality is impossible with 25 openings, so one is the tightest honest
    # bound.
    worst_label_skew = 0
    for half in ("dev", "test"):
        counts = [
            sum(1 for q in QUESTIONS
                if SPLIT[q.question] == half and q.label == lab)
            for lab in ("numeric", "textual", "hybrid")
        ]
        worst_label_skew = max(worst_label_skew, max(counts) - min(counts))

    return {
        "by_half": dict(sorted(by_half.items())),
        "cells": dict(sorted(cells.items())),
        "straddling_openings": straddling,
        "worst_label_skew": worst_label_skew,
        "dev_openings": sorted(
            {q.origin for q in QUESTIONS
             if q.phrasing == "free" and SPLIT[q.question] == "dev"}),
        "test_openings": sorted(
            {q.origin for q in QUESTIONS
             if q.phrasing == "free" and SPLIT[q.question] == "test"}),
    }

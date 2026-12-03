"""The hand-written question set's design invariants, which are load-bearing.

The free half of this set exists to measure one thing: how much of the router's
reported accuracy comes from the question and how much comes from the template
frame it is phrased in. That measurement is only valid while the free half's
openings carry no label information, which requires every opening to appear
exactly once per label. If one opening appears twice for ``numeric`` and not at
all for ``hybrid``, the opening becomes a weak label signal, every arm's free
accuracy rises, and the frame/free gap the set was built to estimate shrinks for
a reason that has nothing to do with routing.

That failure is silent. Nothing raises, no arm errors, the report prints and the
numbers look plausible. ``findings/009`` exists because a smaller version of this
set produced plausible per-cell numbers that were wrong, and those at least were
wrong for an honest reason (six questions per cell). An opening imbalance would
be wrong for a dishonest one.

The set is hand-edited across six parallel tuples, which is exactly the shape
where that mistake happens. ``design_summary`` checks the invariants and
``handwritten_probe.py`` refuses to run when one fails, so the live path is
guarded. These tests guard the guard: they fail if a check is deleted or
weakened, which a runtime assertion cannot do for itself.
"""

from __future__ import annotations

import pytest

from chartgen.router.handwritten import (
    DISPUTABLE,
    QUESTIONS,
    SHARED_OPENINGS,
    SPLIT,
    HandQuestion,
    design_summary,
    questions,
    split_summary,
)
from chartgen.router.labels import LABEL_NAMES

LABELS = ("numeric", "textual", "hybrid")


# --------------------------------------------------------------------------
# size and balance
# --------------------------------------------------------------------------
def test_set_is_150_questions():
    # Not an arbitrary number. 25 per cell is what makes a per-cell accuracy
    # worth quoting; findings/006 had 6 and its per-cell numbers did not hold.
    assert len(QUESTIONS) == 150


def test_every_cell_has_the_same_count():
    counts: dict[str, int] = {}
    for q in QUESTIONS:
        key = f"{q.label}/{q.phrasing}"
        counts[key] = counts.get(key, 0) + 1
    assert sorted(counts) == [
        "hybrid/frame", "hybrid/free",
        "numeric/frame", "numeric/free",
        "textual/frame", "textual/free",
    ]
    assert set(counts.values()) == {25}, counts


def test_design_summary_agrees_that_cells_are_balanced():
    assert design_summary()["balanced"] is True


# --------------------------------------------------------------------------
# the invariant the whole design rests on
# --------------------------------------------------------------------------
def test_every_free_opening_appears_exactly_once_per_label():
    seen: dict[str, list[str]] = {}
    for q in QUESTIONS:
        if q.phrasing == "free":
            seen.setdefault(q.origin, []).append(q.label)
    assert seen, "no free questions found at all"
    for opening, labels in sorted(seen.items()):
        assert sorted(labels) == ["hybrid", "numeric", "textual"], (
            f"opening {opening!r} has labels {sorted(labels)}; it must appear "
            f"exactly once per label or it leaks label information"
        )


def test_declared_openings_match_the_openings_actually_used():
    used = {q.origin for q in QUESTIONS if q.phrasing == "free"}
    assert sorted(used) == sorted(SHARED_OPENINGS)


def test_there_are_25_shared_openings():
    assert len(SHARED_OPENINGS) == 25
    assert len(set(SHARED_OPENINGS)) == 25, "SHARED_OPENINGS contains a duplicate"


def test_design_summary_agrees_openings_are_balanced():
    d = design_summary()
    assert d["openings_label_balanced"] is True
    assert d["openings_declared_match_used"] is True
    assert d["n_shared_openings"] == 25


# --------------------------------------------------------------------------
# the other leaks, which are cheaper to prevent than to find
# --------------------------------------------------------------------------
def test_no_company_is_confined_to_a_single_label():
    # A company that only ever appears under one label would leak that label as
    # surely as an opening would, and is easier to introduce by accident because
    # it is invisible in the per-label tuples.
    assert design_summary()["companies_under_one_label"] == []


def test_no_duplicate_questions():
    # A duplicated question is counted twice in its cell and silently reweights
    # that cell's accuracy.
    assert design_summary()["duplicate_questions"] == []


def test_question_texts_are_unique_the_long_way():
    # The same property, checked without going through design_summary, so this
    # still fails if design_summary's own check is removed.
    texts = [q.question for q in QUESTIONS]
    assert len(texts) == len(set(texts))


def test_disputable_entries_all_exist_in_the_set():
    # A stale string in the one list that documents the set's weak points is
    # worse than no list at all. This caught a real stale entry on 2026-11-17.
    texts = {q.question for q in QUESTIONS}
    stale = [q for q in DISPUTABLE if q not in texts]
    assert stale == [], f"DISPUTABLE names questions not in the set: {stale}"
    assert design_summary()["stale_disputable"] == []


# --------------------------------------------------------------------------
# well-formedness
# --------------------------------------------------------------------------
def test_labels_are_only_the_three_route_classes():
    assert {q.label for q in QUESTIONS} == set(LABELS)


def test_labels_match_the_router_label_vocabulary():
    # If the router's label names and this set's labels ever diverge, every
    # question becomes unscoreable, so tie them together here.
    assert set(LABELS) <= set(LABEL_NAMES)


def test_phrasings_are_only_frame_and_free():
    assert {q.phrasing for q in QUESTIONS} == {"frame", "free"}


def test_every_question_names_an_origin():
    missing = [q.question for q in QUESTIONS if not q.origin]
    assert missing == []


def test_free_origins_are_openings_and_frame_origins_are_template_ids():
    openings = set(SHARED_OPENINGS)
    for q in QUESTIONS:
        if q.phrasing == "free":
            assert q.origin in openings, (
                f"free question has origin {q.origin!r}, which is not a shared "
                f"opening: {q.question!r}"
            )
        else:
            assert q.origin not in openings, (
                f"frame question has origin {q.origin!r}, which is a shared "
                f"opening; frame origins should be template ids: {q.question!r}"
            )


def test_frame_origins_look_like_template_ids():
    # The generator's ids are prefixed by label. A frame question modelled on a
    # template of a different label is probably a copy-paste slip.
    prefixes = {"numeric": "num_", "textual": "txt_", "hybrid": "hyb_"}
    wrong = [
        (q.label, q.origin) for q in QUESTIONS
        if q.phrasing == "frame" and not q.origin.startswith(prefixes[q.label])
    ]
    assert wrong == [], f"frame origin does not match its label: {wrong}"


def test_questions_are_nonempty_and_stripped():
    for q in QUESTIONS:
        assert q.question == q.question.strip(), f"whitespace: {q.question!r}"
        assert len(q.question) > 10, f"suspiciously short: {q.question!r}"


def test_questions_are_frozen():
    q = QUESTIONS[0]
    assert isinstance(q, HandQuestion)
    with pytest.raises(Exception):
        q.question = "mutated"  # type: ignore[misc]


# --------------------------------------------------------------------------
# the accessor
# --------------------------------------------------------------------------
def test_questions_filters_by_label():
    for label in LABELS:
        got = questions(label=label)
        assert len(got) == 50
        assert {q.label for q in got} == {label}


def test_questions_filters_by_phrasing():
    for phrasing in ("frame", "free"):
        got = questions(phrasing=phrasing)
        assert len(got) == 75
        assert {q.phrasing for q in got} == {phrasing}


def test_questions_filters_by_both():
    got = questions(label="textual", phrasing="free")
    assert len(got) == 25
    assert all(q.label == "textual" and q.phrasing == "free" for q in got)


def test_questions_unfiltered_returns_everything_as_a_copy():
    got = questions()
    assert len(got) == len(QUESTIONS)
    got.clear()
    assert len(QUESTIONS) == 150, "questions() handed out a mutable view"


# --------------------------------------------------------------------------
# the frame half should exercise many templates, not one a dozen times
# --------------------------------------------------------------------------
def test_frame_half_spans_many_distinct_templates():
    # 18 at 36 questions. A frame half built on a handful of templates measures
    # those templates rather than the training distribution.
    n = design_summary()["frame_templates_used"]
    assert n >= 60, f"only {n} distinct frame templates"


def test_metric_words_reach_the_textual_half():
    # The contrastive case the generator deliberately builds is a metric word
    # whose answer is still prose. A free half with no such questions skips the
    # hardest case; see findings/009.
    by_label = design_summary()["questions_naming_a_metric_by_label"]
    assert by_label.get("textual", 0) >= 10, (
        f"only {by_label.get('textual', 0)} textual questions name a metric"
    )


# ---------------------------------------------------------------------------
# the dev/test split
# ---------------------------------------------------------------------------
# Every honest number from 2026-11-23 onward depends on configuration choices
# being made on dev and reported on test. The 2026-11-18 LoRA grid did both on
# the same 150 questions, and its p=0.035 did not survive a correction for the
# six configurations it chose among. These tests guard the fix.
def test_every_question_is_assigned_to_exactly_one_half():
    assert len(SPLIT) == len(QUESTIONS)
    assert set(SPLIT.values()) == {"dev", "test"}
    for q in QUESTIONS:
        assert q.question in SPLIT


def test_no_opening_straddles_the_split():
    # THE contamination test. The three questions sharing an opening are
    # near-paraphrases in structure, so splitting rows at random would put one
    # in dev and another in test and the "held-out" half would not be held out.
    assert split_summary()["straddling_openings"] == []


def test_each_label_is_within_one_question_of_balanced_on_each_side():
    # Exact equality is impossible with 25 openings across 3 labels, so one is
    # the tightest honest bound.
    assert split_summary()["worst_label_skew"] <= 1


def test_both_halves_are_substantial():
    s = split_summary()["by_half"]
    assert s["dev"] >= 60 and s["test"] >= 60, s
    assert abs(s["dev"] - s["test"]) <= 6, s


def test_dev_and_test_are_disjoint_and_cover_everything():
    dev = {q.question for q in questions(split="dev")}
    test = {q.question for q in questions(split="test")}
    assert dev & test == set()
    assert dev | test == {q.question for q in QUESTIONS}


def test_every_cell_appears_on_both_sides():
    # A half missing a whole cell could not support a per-cell claim.
    for half in ("dev", "test"):
        for label in LABELS:
            for phrasing in ("frame", "free"):
                got = questions(label=label, phrasing=phrasing, split=half)
                assert got, f"{half}/{label}/{phrasing} is empty"


def test_split_is_stable_across_calls():
    # Two reports are only comparable if the split did not move between them.
    from chartgen.router.handwritten import split_assignment

    assert split_assignment() == SPLIT
    assert split_assignment() == split_assignment()


def test_questions_rejects_an_unknown_split():
    with pytest.raises(ValueError):
        questions(split="validation")


def test_split_all_is_the_whole_set():
    assert len(questions(split="all")) == 150
    assert len(questions(split=None)) == 150

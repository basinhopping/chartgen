"""The natural-phrasing pipeline: filtering, dedup, rebalancing, and the leak check.

This corpus is built once and then trained on for days, so a mistake here does
not look like a failure. It looks like a finished experiment whose conclusion is
wrong. The three ways that can happen, and the tests that guard them:

1. **The filter drops the target distribution.** The first version of
   ``is_acceptable`` required an interrogative opening and rejected 11 of the 75
   hand-written free questions, which are the exact phrasing style the generator
   is meant to produce. Guarded by
   ``test_filter_accepts_every_handwritten_free_question``, which is a
   regression test for a bug that was real.

2. **The corpus swaps one leak for another.** If the rewriter opens every
   numeric question the same way, training on it teaches a new shortcut instead
   of removing the old one, and accuracy would look fine. Guarded by the NMI
   tests and by ``test_audit_detects_a_leaking_rewriter``, which runs a
   deliberately leaking fake and asserts the audit catches it.

3. **Rebalancing silently unbalances the classes.** A training set whose label
   priors shift is not comparable to the one it is being compared against.

``FakeParaphraser`` makes all of it runnable with no torch, no weights and no
network, which matters because three entries in findings/ were caused by code
only exercisable on the node.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from chartgen.router.datagen import Example, generate
from chartgen.router.handwritten import questions as hw_questions
from chartgen.router.labels import LABEL_NAMES
from chartgen.router.paraphrase import (
    SIGNATURE_LENGTHS,
    TRAIN_CONDITIONS,
    FakeParaphraser,
    ParaphraseConfig,
    audit,
    clean,
    dedupe,
    handwritten_free_floor,
    is_acceptable,
    mix,
    normalise_for_dedup,
    opening_label_nmi,
    paraphrase_corpus,
    read_corpus,
    rebalance,
    signature,
    write_corpus,
)


def _ex(question: str, label: str = "numeric") -> Example:
    return Example(question=question, label=label, template_id="t", difficulty="easy")


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def test_config_validates_and_tags():
    c = ParaphraseConfig().validate()
    assert "n5" in c.tag()


def test_config_rejects_impossible_settings():
    # A run that takes hours must refuse a bad setting in the first second.
    for kwargs in (
        {"n_per_example": 0},
        {"temperature": 0.0},
        {"temperature": 3.0},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"max_new_tokens": 4},
        {"batch_size": 0},
        {"max_per_signature_label": 0},
        {"signature_tokens": 0},
    ):
        with pytest.raises(ValueError):
            ParaphraseConfig(**kwargs).validate()


# ---------------------------------------------------------------------------
# cleaning
# ---------------------------------------------------------------------------
def test_clean_strips_list_markers_and_quotes():
    assert clean("1. what was apple revenue") == "what was apple revenue"
    assert clean("- what was apple revenue") == "what was apple revenue"
    assert clean('"what was apple revenue"') == "what was apple revenue"
    assert clean("  2)   what   was  apple ") == "what was apple"


def test_clean_collapses_whitespace():
    assert clean("what\t was   apple") == "what was apple"


# ---------------------------------------------------------------------------
# acceptance, including the regression
# ---------------------------------------------------------------------------
def test_filter_accepts_every_handwritten_free_question():
    # THE regression test. The hand-written free half IS the target
    # distribution: 75 questions written to sound like a person. A filter that
    # rejects any of them is rejecting what it is supposed to keep.
    rejected = [
        (reason, q.question)
        for q in hw_questions(phrasing="free")
        for ok, reason in [is_acceptable(q.question)]
        if not ok
    ]
    assert rejected == [], f"filter rejects target-distribution questions: {rejected}"


def test_filter_rejects_model_chatter():
    for text in (
        "Here are 5 rewrites of your question about Apple revenue",
        "Sure, here's a rewrite: what was apple revenue",
        "Original: what was apple revenue in 2024",
    ):
        ok, reason = is_acceptable(text)
        assert not ok and reason == "model_meta", (text, reason)


def test_filter_rejects_template_frames():
    # A rewrite that kept the template's shape is not natural phrasing, and
    # counting it as such would inflate the variety being measured.
    ok, reason = is_acceptable("What was Apple's revenue in 2024?")
    assert not ok and reason == "template_frame"
    ok, reason = is_acceptable("Rank companies by total assets for fiscal 2025")
    assert not ok and reason == "template_frame"


def test_filter_rejects_empty_short_and_long():
    assert is_acceptable("")[1] == "empty"
    assert is_acceptable("hi")[1] == "too_short"
    assert is_acceptable("word " * 100)[1] == "too_long"


def test_filter_rejects_too_few_words():
    ok, reason = is_acceptable("apple revenue plz")
    assert not ok and reason == "too_few_words"


def test_filter_rejects_a_rewrite_identical_to_its_source():
    src = _ex("what was apple's gross profit in 2024")
    ok, reason = is_acceptable(src.question, src)
    assert not ok and reason == "identical_to_source"


def test_filter_rejects_multiline():
    assert is_acceptable("what was apple revenue\nand also microsoft")[1] == "multiline"


# ---------------------------------------------------------------------------
# dedup
# ---------------------------------------------------------------------------
def test_normalise_for_dedup_is_order_insensitive():
    a = normalise_for_dedup("what was Apple revenue in 2024?")
    b = normalise_for_dedup("Apple revenue 2024 what was in")
    assert a == b


def test_normalise_for_dedup_ignores_possessive_s():
    # Depunctuating "Apple's" leaves a stray one-letter token, which used to
    # stop two spellings of the same question from deduping.
    a = normalise_for_dedup("what was Apple's revenue in 2024?")
    b = normalise_for_dedup("Apple revenue 2024 what was in")
    assert a == b


def test_dedupe_drops_exact_and_reordered_duplicates():
    rows = [
        _ex("what was apple revenue in 2024"),
        _ex("What was Apple revenue in 2024"),          # case-only
        _ex("apple revenue 2024 in what was"),          # reordered
        _ex("how much did microsoft spend on research"),
    ]
    kept, dropped = dedupe(rows)
    assert len(kept) == 2
    assert dropped == 2


def test_dedupe_keeps_first_occurrence():
    rows = [_ex("first version here ok"), _ex("here ok first version")]
    kept, _ = dedupe(rows)
    assert kept[0].question == "first version here ok"


# ---------------------------------------------------------------------------
# the leak measure
# ---------------------------------------------------------------------------
def test_signature_is_the_first_n_normalised_words():
    assert signature("What's the gist of Amazon's commentary?", 3) == "what s the"
    assert signature("Quick question, does Oracle say", 2) == "quick question"


def test_nmi_is_zero_when_the_opening_says_nothing():
    # Same opening under every label: the opening is uninformative.
    rows = [_ex("ok so what about this thing", lab) for lab in LABEL_NAMES] * 4
    assert opening_label_nmi(rows, 2) == pytest.approx(0.0, abs=1e-9)


def test_nmi_is_one_when_the_opening_determines_the_label():
    rows = []
    for lab in LABEL_NAMES:
        for i in range(5):
            rows.append(_ex(f"{lab} opener words number {i}", lab))
    assert opening_label_nmi(rows, 1) == pytest.approx(1.0, abs=1e-6)


def test_handwritten_free_half_has_no_opening_leak_at_two_tokens():
    # The curated set is built so each opening appears exactly once per label.
    # At a 2-word signature that construction shows up as exactly zero, which
    # is what makes it a usable floor for judging a generated corpus.
    assert handwritten_free_floor(2) == pytest.approx(0.0, abs=1e-9)


def test_template_corpus_leaks_badly_which_is_the_whole_problem():
    # findings/003 found this qualitatively. This is the number.
    tmpl = generate(n_per_class=60, seed=0)
    assert opening_label_nmi(tmpl, 2) > 0.8
    assert opening_label_nmi(tmpl, 3) > 0.9


def test_floor_rises_with_signature_length_so_one_number_is_not_enough():
    # The reason audit reports a curve: a longer signature eats into the body
    # of the question, which legitimately does carry label information, so the
    # floor is not zero at every length.
    vals = [handwritten_free_floor(n) for n in SIGNATURE_LENGTHS]
    assert vals == sorted(vals), vals
    assert vals[0] < vals[-1]


# ---------------------------------------------------------------------------
# rebalancing
# ---------------------------------------------------------------------------
def test_rebalance_caps_an_overused_opening():
    # One opening across all three labels, so it survives the cross-label
    # requirement and the cap is what limits it.
    rows = [_ex(f"how much was thing number n{i}", "numeric") for i in range(40)]
    rows += [_ex(f"how much was thing number t{i}", "textual") for i in range(40)]
    rows += [_ex(f"how much was thing number h{i}", "hybrid") for i in range(40)]
    cfg = ParaphraseConfig(max_per_signature_label=5).validate()
    kept, drops = rebalance(rows, cfg)
    from collections import Counter

    counts = Counter((signature(e.question, 3), e.label) for e in kept)
    assert max(counts.values()) <= 5
    assert drops["dropped_cap"] > 0


def test_rebalance_leaves_the_classes_balanced():
    # Openings shared across all three labels, unevenly, so the balancing step
    # has something to do. The earlier fixture gave each label its OWN opening,
    # which the cross-label requirement now correctly deletes entirely, so it
    # could no longer test class balance.
    rows = []
    for i in range(30):
        rows.append(_ex(f"alpha beta gamma {i}", "numeric"))
    for i in range(12):
        rows.append(_ex(f"alpha beta gamma t{i}", "textual"))
    for i in range(20):
        rows.append(_ex(f"alpha beta gamma h{i}", "hybrid"))
    kept, _ = rebalance(rows, ParaphraseConfig(max_per_signature_label=50).validate())
    from collections import Counter

    counts = Counter(e.label for e in kept)
    assert kept, "nothing survived"
    assert len(set(counts.values())) == 1, counts
    # Equalised to the smallest label, which is textual at 12.
    assert set(counts.values()) == {12}, counts


def test_rebalance_output_order_is_stable():
    rows = [_ex(f"word one two n{i}", "numeric") for i in range(6)]
    rows += [_ex(f"word one two t{i}", "textual") for i in range(6)]
    rows += [_ex(f"word one two h{i}", "hybrid") for i in range(6)]
    cfg = ParaphraseConfig().validate()
    a, _ = rebalance(rows, cfg)
    b, _ = rebalance(list(rows), cfg)
    assert [e.question for e in a] == [e.question for e in b]


def test_rebalance_on_empty_input_is_not_a_crash():
    kept, drops = rebalance([], ParaphraseConfig().validate())
    assert kept == []
    assert drops["dropped_cap"] == 0


# ---------------------------------------------------------------------------
# the pass, end to end, with no torch
# ---------------------------------------------------------------------------
def test_paraphrase_corpus_produces_labelled_natural_examples():
    # require_labels=1 because this checks plumbing, not de-leaking. At the
    # default of 3, a small fixture whose openings do not happen to span all
    # three labels correctly yields an empty corpus, which would make this test
    # fail for a reason it is not about.
    src = generate(n_per_class=10, seed=0)
    cfg = ParaphraseConfig(n_per_example=4, batch_size=4,
                           require_labels=1).validate()
    res = paraphrase_corpus(src, FakeParaphraser(n_per_example=4), cfg)
    assert res.examples
    assert all(e.source == "natural" for e in res.examples)
    assert all(e.label in LABEL_NAMES for e in res.examples)
    assert res.stats["n_sources"] == len(src)
    assert res.stats["final"] == len(res.examples)


def test_paraphrase_corpus_keeps_the_source_label():
    # Label preservation is the one thing that cannot be checked mechanically
    # on real output, so at minimum the plumbing must not scramble it.
    src = [_ex("what was apple revenue in 2024", "textual")]
    # One source means one label, so require_labels=3 would correctly drop
    # everything. This test is about the label surviving the pipeline.
    cfg = ParaphraseConfig(n_per_example=3, batch_size=1,
                           require_labels=1).validate()
    res = paraphrase_corpus(src, FakeParaphraser(n_per_example=3), cfg)
    assert {e.label for e in res.examples} == {"textual"}


def test_paraphrase_corpus_records_why_lines_were_dropped():
    # A filter that discards most of its input for an unknown reason cannot be
    # tuned, so the histogram is part of the contract.
    src = generate(n_per_class=6, seed=1)
    res = paraphrase_corpus(src, FakeParaphraser(),
                            ParaphraseConfig(batch_size=2, require_labels=1))
    assert isinstance(res.stats["rejection_reasons"], dict)
    assert sum(res.stats["rejection_reasons"].values()) == res.stats["raw_lines"]


def test_paraphrase_corpus_refuses_a_broken_batcher():
    class Broken:
        def complete(self, batches):
            return ["one line"]          # wrong length on purpose

    src = generate(n_per_class=6, seed=0)
    with pytest.raises(RuntimeError, match="batching is broken"):
        paraphrase_corpus(src, Broken(), ParaphraseConfig(batch_size=4))


def test_audit_reports_a_high_leak_for_a_leaking_corpus():
    # The failure the audit exists to catch: each route class has its own
    # opening. Accuracy on such a corpus would look fine and the corpus would
    # be worthless, so this must be visible BEFORE any training time is spent.
    #
    # Constructed directly rather than by comparing two fake rewriters. That
    # comparison was fragile: the deliberately leaking fake emits only two
    # opening patterns, so after equalisation it scored LOWER than the clean
    # one and the test failed while both the measure and the filter were
    # working correctly.
    leaky = []
    for lab in ("numeric", "textual", "hybrid"):
        for i in range(15):
            leaky.append(_ex(f"{lab} specific opening here {i}", lab))
    report = audit(leaky, generate(n_per_class=10, seed=0))
    assert report["nmi_by_signature_length"]["n2"]["natural"] > 0.9
    assert report["nmi_by_signature_length"]["n2"][
        "fraction_of_gap_closed"] < 0.2


def test_audit_reports_no_leak_for_a_balanced_corpus():
    # The other side: openings shared evenly across labels, which is the
    # property the hand-written free half has by construction.
    clean = []
    for opening in ("ok so", "quick q", "do you know", "any idea"):
        for lab in ("numeric", "textual", "hybrid"):
            for i in range(5):
                clean.append(_ex(f"{opening} about the thing {lab} {i}", lab))
    report = audit(clean, generate(n_per_class=10, seed=0))
    assert report["nmi_by_signature_length"]["n2"]["natural"] == pytest.approx(
        0.0, abs=1e-9)
    assert report["nmi_by_signature_length"]["n2"][
        "fraction_of_gap_closed"] > 0.95


def test_audit_reports_the_curve_with_floor_and_ceiling():
    src = generate(n_per_class=10, seed=0)
    res = paraphrase_corpus(src, FakeParaphraser(),
                            ParaphraseConfig(batch_size=4, require_labels=1))
    a = audit(res.examples, src)
    curve = a["nmi_by_signature_length"]
    assert set(curve) == {f"n{n}" for n in SIGNATURE_LENGTHS}
    for row in curve.values():
        assert "natural" in row and "handwritten_free_floor" in row
        assert "template" in row and "reduction_vs_template" in row


# ---------------------------------------------------------------------------
# conditions and io
# ---------------------------------------------------------------------------
def test_mix_builds_the_three_conditions():
    t = [_ex("template one two three")]
    n = [_ex("natural one two three"), _ex("natural four five six")]
    assert len(mix(t, n, "template")) == 1
    assert len(mix(t, n, "natural")) == 2
    assert len(mix(t, n, "both")) == 3
    assert set(TRAIN_CONDITIONS) == {"template", "both", "natural"}


def test_mix_rejects_an_unknown_condition():
    with pytest.raises(ValueError):
        mix([], [], "whatever")


def test_write_and_read_corpus_round_trips_with_a_stats_sidecar():
    src = generate(n_per_class=6, seed=0)
    res = paraphrase_corpus(src, FakeParaphraser(),
                            ParaphraseConfig(batch_size=2, require_labels=1))
    with tempfile.TemporaryDirectory() as tmp:
        p = write_corpus(res, Path(tmp) / "nat.jsonl")
        back = read_corpus(p)
        assert [e.question for e in back] == [e.question for e in res.examples]
        assert [e.label for e in back] == [e.label for e in res.examples]
        side = json.loads(p.with_suffix(p.suffix + ".stats.json").read_text())
        assert side["final"] == len(res.examples)


def test_read_corpus_refuses_a_bad_label():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "bad.jsonl"
        p.write_text(json.dumps({
            "question": "what was apple revenue", "label": "nonsense",
            "template_id": "t", "difficulty": "easy",
        }) + "\n")
        with pytest.raises(ValueError, match="nonsense"):
            read_corpus(p)


# ---------------------------------------------------------------------------
# cross-label presence, which is what actually removes the leak
# ---------------------------------------------------------------------------
# The 2026-11-26 run failed its audit at 63.9% with the cap working exactly as
# designed, 10 per opening per label. A cap bounds how often an opening appears
# under ONE label and says nothing about the others, so a long tail of openings
# each appearing under a single label still predicted the label perfectly.
def _leaky_rows():
    """Three label-neutral openings plus two that appear under one label only."""
    rows = []
    for lab in ("numeric", "textual", "hybrid"):
        for i in range(6):
            rows.append(_ex(f"ok so whats the {lab} thing {i}", lab))
        for i in range(5):
            rows.append(_ex(f"quick q about {lab} {i}", lab))
        for i in range(4):
            rows.append(_ex(f"do you know {lab} {i}", lab))
    for i in range(12):
        rows.append(_ex(f"how much was the number {i}", "numeric"))
    for i in range(10):
        rows.append(_ex(f"what does it say {i}", "textual"))
    return rows


def test_requiring_all_labels_drives_the_leak_to_zero():
    rows = _leaky_rows()
    assert opening_label_nmi(rows, 3) > 0.2, "fixture is not leaky enough to test"
    cfg = ParaphraseConfig(max_per_signature_label=1000,
                           require_labels=3).validate()
    kept, _ = rebalance(rows, cfg)
    assert opening_label_nmi(kept, 3) == pytest.approx(0.0, abs=1e-9)


def test_requiring_one_label_leaves_the_leak_in():
    # The control for the test above: with the requirement relaxed, the
    # single-label openings survive and the opening still predicts the label.
    rows = _leaky_rows()
    cfg = ParaphraseConfig(max_per_signature_label=1000,
                           require_labels=1).validate()
    kept, _ = rebalance(rows, cfg)
    assert opening_label_nmi(kept, 3) > 0.05


def test_single_label_openings_are_dropped_and_counted():
    rows = _leaky_rows()
    cfg = ParaphraseConfig(max_per_signature_label=1000,
                           require_labels=3).validate()
    kept, drops = rebalance(rows, cfg)
    survivors = {signature(e.question, 3) for e in kept}
    assert "how much was" not in survivors
    assert "what does it" not in survivors
    assert drops["dropped_single_label"] == 22      # 12 numeric + 10 textual


def test_surviving_openings_are_balanced_across_labels():
    # The property that makes NMI zero: every surviving opening contributes the
    # same number of questions to each label.
    rows = _leaky_rows()
    cfg = ParaphraseConfig(max_per_signature_label=1000,
                           require_labels=3).validate()
    kept, _ = rebalance(rows, cfg)
    from collections import Counter

    per = Counter((signature(e.question, 3), e.label) for e in kept)
    openings = {s for s, _ in per}
    assert openings, "nothing survived"
    for sig in openings:
        counts = [per[(sig, lab)] for lab in ("numeric", "textual", "hybrid")]
        assert len(set(counts)) == 1, (sig, counts)


def test_class_balance_truncation_does_not_reintroduce_the_leak():
    # The subtle one. The final class-balance step used to take the first N of
    # each label, which removed whole openings from one label while leaving
    # them in another and put the leak straight back. A four-opening fixture
    # collapsed to one surviving opening that way, and only scored 0.0000
    # because a single opening cannot carry information. Truncation now cycles
    # across openings, so several survive AND stay balanced.
    rows = _leaky_rows()
    cfg = ParaphraseConfig(max_per_signature_label=1000,
                           require_labels=3).validate()
    kept, _ = rebalance(rows, cfg)
    survivors = {signature(e.question, 3) for e in kept}
    assert len(survivors) >= 3, f"truncation collapsed to {survivors}"
    assert opening_label_nmi(kept, 3) == pytest.approx(0.0, abs=1e-9)


def test_require_labels_is_validated():
    for bad in (0, 4, -1):
        with pytest.raises(ValueError):
            ParaphraseConfig(require_labels=bad).validate()


def test_default_require_labels_is_three_and_is_strict():
    # The default is the strict setting on purpose: it is the only value that
    # drives the opening/label leak to zero, and the 2026-11-26 run failed its
    # audit precisely because no such requirement existed.
    assert ParaphraseConfig().require_labels == 3
    single_label = [_ex(f"only numeric openings here {i}", "numeric")
                    for i in range(20)]
    kept, drops = rebalance(single_label, ParaphraseConfig().validate())
    assert kept == []
    assert drops["dropped_single_label"] == 20

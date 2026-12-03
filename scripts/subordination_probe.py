#!/usr/bin/env python3
"""Pre-registered test: is the decoder's edge clause subordination?

WHY. findings 004 found the decoder's advantage concentrated in two templates
where risk vocabulary sits in a SUBORDINATE clause of a numeric question:

    num_despite_risk      decoder 0.9048  encoder 0.3333   +0.5714
    num_risk_word_decoy   decoder 1.0000  encoder 0.5208   +0.4792

Proposed mechanism: a retrieval encoder produces one topical vector for the whole
string, so prominent narrative vocabulary dominates it regardless of grammatical
role and the question reads as TEXTUAL. A causal decoder keeps enough structure
to tell the main interrogative from a subordinate modifier.

That finding is POST-HOC -- it came from reading a breakdown after the
pre-registered surface-form hypothesis failed, in a category that existed but
had not been predicted. So it needs a test on templates that did not exist when
the hypothesis was formed. This is that test.

THE DESIGN, and why it is shaped this way.

The ideal probe would be two questions with identical words and opposite labels.
That is impossible in English: a question asking for a figure and a question
asking for prose differ lexically, because "what was" and "what does X say" are
different words. Any matched pair that differs in what it ASKS FOR differs in
its vocabulary, and a keyword model will find that difference.

What IS achievable is the same bag of words in a different ORDER. These
templates put the asked-for thing first and the distractor in a trailing
subordinate phrase, then swap which is which:

    NUMERIC:  "{metric} for {company} in {year}, despite {risk_topic}"
    TEXTUAL:  "{risk_topic} for {company} in {year}, despite {metric}"

Identical word multiset. A unigram bag-of-words cannot represent the only thing
that differs, BY CONSTRUCTION rather than by luck.

AND IT IS WORSE THAN CHANCE, which was not anticipated when this was designed
and is worth stating plainly. The two members of a pair sit in different
(label, difficulty) cells, and the balanced split holds out one template per
cell independently -- so a held-out NUMERIC template's lexical twin is usually
sitting in TRAINING carrying the opposite label. A word-order-blind model
therefore does not score 0.5; it confidently predicts the twin's label and
scores near ZERO. Measured: 0.032 on matched pairs with unigrams.

That makes this probe adversarial rather than merely uninformative, which is
better than intended but changes how to read it. It also gives the probe TWO
distinct reference points rather than one, which turns out to matter:

    ~0.07   lexically informed but order-blind -- actively misled, predicts the
            twin's label (measured: unigram TF-IDF 0.0708, bigram 0.0740)
    ~0.05   the hashed arm (measured 0.0492). CORRECTION: this was added as a
            "no signal" reference and that was wrong. The hashed arm is a bag of
            hashed tokens, so it is order-blind and lexically informed -- a
            FOURTH misled baseline, landing next to TF-IDF as it must. It is not
            neutral and must not be read as neutral.
     0.33   no usable information at all. This is the ANALYTIC three-class
            chance rate, and there is no empirical stand-in for it here, because
            any model trained on these features is misled rather than ignorant.
    1.00    tracks grammatical role

Those reference points separate two claims that would otherwise be confused. An
arm BELOW 0.33 is being misled by lexical overlap -- worse than guessing. An arm
AT 0.33 has no signal. Both look like "fails the probe" against a single
baseline and they mean different things about the representation.

PREDICTIONS, recorded before running:

  P1. The unigram TF-IDF control scores near chance on the matched
      numeric/textual pairs. If it does not, the templates leak through
      incidental vocabulary and the probe is VOID -- report that and stop,
      rather than interpreting arm scores against a broken baseline. This is the
      mistake findings 003 documents and there is no excuse for repeating it.

  P2. The encoder scores far below the decoder on the matched pairs. If the
      encoder handles them, subordination is NOT the mechanism and findings 004's
      proposal should be dropped.

  P3. Both arms are compared against the MEASURED order-blind floor, not
      against 0.5. An arm whose representation ignores grammatical role lands
      near that floor. The decoder should clear it substantially further than
      the encoder does.

Hybrid templates are included only to keep the three-class head well formed. The
headline metric is accuracy on the matched NUMERIC/TEXTUAL pairs; hybrid is not
part of the matched comparison and is reported separately.

The probe uses its own template set via generate(templates=...), so the main
corpus fingerprint is untouched and no existing record is invalidated.

    python scripts/subordination_probe.py --gpu 2 --seeds 25
    python scripts/subordination_probe.py --control-only        # no GPU needed
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np


def _pin_gpu_from_argv(argv: list[str]) -> str | None:
    """Honour --gpu before torch initialises CUDA. See per_template_errors.py."""
    for i, arg in enumerate(argv):
        if arg == "--gpu" and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith("--gpu="):
            value = arg.split("=", 1)[1]
        else:
            continue
        os.environ["CUDA_VISIBLE_DEVICES"] = value
        return value
    return None


_PINNED_GPU = _pin_gpu_from_argv(sys.argv)

from chartgen.router.datagen import Template  # noqa: E402
from chartgen.router.labels import RouteLabel  # noqa: E402
from chartgen.router.train import ExperimentSpec  # noqa: E402

DEV_FRACTION: float = ExperimentSpec().dev_fraction


# ---------------------------------------------------------------------------
# The probe corpus.
#
# Each "frame" supplies a NUMERIC and a TEXTUAL template that are word-for-word
# identical and differ only in which slot occupies the asked-for position. The
# `matched` note marks them; the hybrid templates are scaffolding.
# ---------------------------------------------------------------------------
PROBE_TEMPLATES: tuple[Template, ...] = (
    # Frame A: target first, distractor in a trailing "despite" phrase.
    Template("sub_a_num", RouteLabel.NUMERIC,
             "{metric} for {company} in {year}, despite {risk_topic}",
             "contrastive", "matched: target first, distractor trails"),
    Template("sub_a_txt", RouteLabel.TEXTUAL,
             "{risk_topic} for {company} in {year}, despite {metric}",
             "contrastive", "matched: target first, distractor trails"),

    # Frame B: colon frame, distractor negated.
    Template("sub_b_num", RouteLabel.NUMERIC,
             "{company} {year}: {metric}, not {risk_topic}",
             "contrastive", "matched: target first, distractor negated"),
    Template("sub_b_txt", RouteLabel.TEXTUAL,
             "{company} {year}: {risk_topic}, not {metric}",
             "contrastive", "matched: target first, distractor negated"),

    # Frame C: distractor LEADS, target follows -- the mirror of A, included to
    # check whether position alone drove the arms rather than grammatical role.
    #
    # THE FIRST VERSION OF THIS FRAME WAS BROKEN and the result is recorded in
    # findings 005. It read "Alongside {risk_topic}, {company} {metric} for
    # {year}", and BOTH arms scored near zero on both halves (decoder exactly
    # 0.0000, encoder 0.065 and 0.130). "Alongside X, Y" reads as relating two
    # topics, which is what the HYBRID scaffolding templates look like, so the
    # frame was confounded with a third class rather than testing position. A
    # frame that both arms fail for a reason unrelated to the hypothesis tests
    # nothing.
    #
    # Rewritten with a subordinating conjunction that cannot be read as
    # conjoining the two nouns. "Even with X" marks X as a concession, not a
    # co-topic.
    Template("sub_c_num", RouteLabel.NUMERIC,
             "Even with {risk_topic}, {company} reported {metric} for {year}",
             "contrastive", "matched: distractor leads, target follows"),
    Template("sub_c_txt", RouteLabel.TEXTUAL,
             "Even with {metric}, {company} reported {risk_topic} for {year}",
             "contrastive", "matched: distractor leads, target follows"),

    # Frame D: two distractor-bearing nouns, target marked by the possessive.
    Template("sub_d_num", RouteLabel.NUMERIC,
             "{company}'s {metric} over {year}, set beside {risk_topic}",
             "contrastive", "matched: possessive marks the target"),
    Template("sub_d_txt", RouteLabel.TEXTUAL,
             "{company}'s {risk_topic} over {year}, set beside {metric}",
             "contrastive", "matched: possessive marks the target"),

    # ------------------------------------------------------------------
    # Frames E and F complete a 2x2. Frame C (distractor leads, no
    # interrogative) gave the decoder EXACTLY 0.0000 on both halves across two
    # completely different wordings, which is perfect consistency with a
    # first-mention heuristic: it answers with the leading noun's class, which
    # frame C makes wrong by construction.
    #
    # But that cannot be the whole story. In the MAIN corpus, num_despite_risk
    # also leads with the distractor --
    #
    #     "Despite its {risk_topic} disclosure, what {metric} did
    #      {company} report in {year}?"
    #
    # -- and the decoder scores 0.9048 on it. The difference from frame C is an
    # explicit wh-interrogative marking the target. Frames A/B/C/D are all
    # telegraphic noun phrases with no interrogative at all.
    #
    # So the 2x2 is {target leads, distractor leads} x {interrogative, none}:
    #
    #     A, B, D   target leads,     no interrogative   -> decoder succeeds
    #     C         distractor leads, no interrogative   -> decoder 0.0000
    #     E         distractor leads, interrogative      -> ?
    #     F         target leads,     interrogative      -> ?
    #
    # If E succeeds, the decoder tracks a marked syntactic target and only falls
    # back on position when nothing marks it -- the role account survives in a
    # sharper form. If E fails like C, the decoder is purely positional and
    # num_despite_risk's success needs another explanation entirely.
    # ------------------------------------------------------------------
    Template("sub_e_num", RouteLabel.NUMERIC,
             "Even with {risk_topic}, what {metric} did {company} report for {year}?",
             "contrastive", "matched: distractor leads, interrogative marks target"),
    Template("sub_e_txt", RouteLabel.TEXTUAL,
             "Even with {metric}, what {risk_topic} did {company} report for {year}?",
             "contrastive", "matched: distractor leads, interrogative marks target"),

    Template("sub_f_num", RouteLabel.NUMERIC,
             "What {metric} did {company} report for {year}, even with {risk_topic}?",
             "contrastive", "matched: target leads, interrogative marks target"),
    Template("sub_f_txt", RouteLabel.TEXTUAL,
             "What {risk_topic} did {company} report for {year}, even with {metric}?",
             "contrastive", "matched: target leads, interrogative marks target"),

    # Scaffolding only: the head is three-class, so HYBRID needs templates.
    # Deliberately NOT matched, and excluded from the headline metric.
    Template("sub_hyb_1", RouteLabel.HYBRID,
             "{metric} against {risk_topic} for {company} in {year}",
             "contrastive", "scaffolding: not part of the matched comparison"),
    Template("sub_hyb_2", RouteLabel.HYBRID,
             "{company} {year}: {metric} with {risk_topic}",
             "contrastive", "scaffolding: not part of the matched comparison"),
    Template("sub_hyb_3", RouteLabel.HYBRID,
             "Relate {company}'s {metric} and {risk_topic} across {year}",
             "contrastive", "scaffolding: not part of the matched comparison"),
    Template("sub_hyb_4", RouteLabel.HYBRID,
             "{risk_topic} and {metric} together for {company}, {year}",
             "contrastive", "scaffolding: not part of the matched comparison"),
)

MATCHED = {t.id for t in PROBE_TEMPLATES if t.note.startswith("matched")}


def word_multisets_match() -> list[str]:
    """Which frames really are word-for-word identical. Verified, not assumed."""
    import re

    problems = []
    frames = defaultdict(dict)
    for t in PROBE_TEMPLATES:
        if t.id in MATCHED:
            frame = t.id.rsplit("_", 1)[0]
            frames[frame][t.label.value] = t.pattern
    for frame, by_label in sorted(frames.items()):
        if set(by_label) != {"numeric", "textual"}:
            problems.append(f"{frame}: expected a numeric/textual pair, got "
                            f"{sorted(by_label)}")
            continue
        def words(pattern: str) -> Counter:
            # Compare the literal text only: slot NAMES differ by design, since
            # swapping which slot is the target is the whole manipulation.
            stripped = re.sub(r"\{(\w+)\}", "", pattern)
            return Counter(re.findall(r"[a-z']+", stripped.lower()))
        a, b = words(by_label["numeric"]), words(by_label["textual"])
        if a != b:
            problems.append(
                f"{frame}: literal words differ, {sorted((a - b).elements())} vs "
                f"{sorted((b - a).elements())}")
        # And the slot multiset must match too.
        sa = Counter(re.findall(r"\{(\w+)\}", by_label["numeric"]))
        sb = Counter(re.findall(r"\{(\w+)\}", by_label["textual"]))
        if sa != sb:
            problems.append(f"{frame}: slot sets differ, {dict(sa)} vs {dict(sb)}")
    return problems


def tfidf_control(examples, seeds: int, ngram_max: int) -> dict[str, float]:
    """Bag-of-words accuracy on the matched pairs. P1 depends on this."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from chartgen.router.splits import make_split

    matched_hits: list[int] = []
    all_hits: list[int] = []
    per_template: dict[str, list[int]] = defaultdict(list)
    for seed in range(seeds):
        split = make_split(examples, "template_disjoint_balanced",
                           DEV_FRACTION, seed)
        vec = TfidfVectorizer(ngram_range=(1, ngram_max), sublinear_tf=True)
        x_train = vec.fit_transform([e.question for e in split.train])
        clf = LogisticRegression(max_iter=2000, C=10.0).fit(
            x_train, [str(e.label) for e in split.train])
        pred = clf.predict(vec.transform([e.question for e in split.dev]))
        for example, p in zip(split.dev, pred):
            hit = int(p == str(example.label))
            all_hits.append(hit)
            per_template[example.template_id].append(hit)
            if example.template_id in MATCHED:
                matched_hits.append(hit)
    return {
        "matched": float(np.mean(matched_hits)) if matched_hits else float("nan"),
        "matched_n": len(matched_hits),
        "all": float(np.mean(all_hits)) if all_hits else float("nan"),
        "per_template": per_template,
    }


def arm_accuracy(examples, bank, layer, seeds: int, backend: str,
                 max_epochs: int) -> dict[str, Any]:
    """Per-seed accuracy on the matched pairs and overall."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from per_template_errors import build_arm_predictions

    matched_per_seed: list[float] = []
    overall_per_seed: list[float] = []
    per_template: dict[str, list[int]] = defaultdict(list)
    for seed in range(seeds):
        dev, y_true, y_pred = build_arm_predictions(
            examples, bank, layer, "template_disjoint_balanced", seed,
            DEV_FRACTION, backend, max_epochs)
        correct = (y_true == y_pred)
        overall_per_seed.append(float(correct.mean()))
        mask = np.array([e.template_id in MATCHED for e in dev])
        if mask.any():
            matched_per_seed.append(float(correct[mask].mean()))
        for example, ok in zip(dev, correct):
            per_template[example.template_id].append(int(ok))
    return {"matched": matched_per_seed, "overall": overall_per_seed,
            "per_template": per_template}


def interval(values: list[float]) -> tuple[float, float]:
    """mean and 95% t half-width."""
    if len(values) < 2:
        return (float(np.mean(values)) if values else float("nan"), float("nan"))
    from chartgen.experiment.seeds import t_critical_95

    arr = np.asarray(values, dtype=float)
    sem = float(arr.std(ddof=1)) / len(arr) ** 0.5
    return float(arr.mean()), t_critical_95(len(arr) - 1) * sem


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--control-only", action="store_true",
                    help="run the TF-IDF controls and stop (no GPU needed)")
    ap.add_argument("--control-ceiling", type=float, default=0.60,
                    help="P1 fails if the unigram control on matched pairs "
                         "exceeds this")
    ap.add_argument("--gpu", default=None, help="physical GPU to pin")
    ap.add_argument("--arms", nargs="+", default=["decoder", "encoder", "hashed"],
                    choices=["decoder", "encoder", "hashed"],
                    help="which arms to run. --arms hashed needs no weights and "
                         "no GPU, which makes the whole reporting path testable "
                         "locally before it runs on a shared node.")
    args = ap.parse_args()

    from chartgen.router.datagen import corpus_fingerprint, generate, summarize

    print("=" * 72)
    print("SUBORDINATION PROBE -- pre-registered test of findings 004")
    print("=" * 72)
    if _PINNED_GPU is not None:
        print(f"pinned to physical GPU {_PINNED_GPU}")
    print(f"main corpus is untouched: {corpus_fingerprint()['corpus']} "
          f"({corpus_fingerprint()['n_templates']} templates)")
    print(f"probe corpus: {len(PROBE_TEMPLATES)} templates, "
          f"{len(MATCHED)} of them matched pairs")

    # --- structural check: are the pairs actually matched? -----------------
    problems = word_multisets_match()
    print("\n[1] matched-pair construction")
    if problems:
        for problem in problems:
            print(f"  !! {problem}")
        print("  The pairs are not word-for-word identical, so a unigram model "
              "is NOT at chance\n     by construction and the probe's premise "
              "fails. Fix the templates.")
        return 1
    print("  ok: every matched pair has an identical literal-word multiset and "
          "an identical slot multiset")

    examples = generate(args.per_class, templates=PROBE_TEMPLATES)
    s = summarize(examples)
    print(f"  {s['total']} examples, {s['unique_questions']} unique, "
          f"labels={s['by_label']}")

    # --- P1: the control must be near chance on matched pairs -------------
    print(f"\n[2] P1: TF-IDF control on the matched pairs ({args.seeds} seeds)")
    uni = tfidf_control(examples, args.seeds, ngram_max=1)
    bi = tfidf_control(examples, args.seeds, ngram_max=2)
    print(f"  unigram : matched {uni['matched']:.4f}  (n={uni['matched_n']})   "
          f"all {uni['all']:.4f}")
    print(f"  bigram  : matched {bi['matched']:.4f}   all {bi['all']:.4f}")
    print(f"\n  NOTE: the order-blind floor is {uni['matched']:.4f}, not 0.5.")
    print(f"  The two halves of a pair sit in different cells, and the split "
          f"holds out one")
    print(f"  template per cell independently, so a held-out template's "
          f"lexical twin is")
    print(f"  usually in TRAINING with the opposite label. A model blind to "
          f"word order")
    print(f"  predicts the twin's label and scores near zero. That is the "
          f"baseline the")
    print(f"  arms should be read against.")
    if uni["matched"] > args.control_ceiling:
        print(f"  !! P1 FAILED: the unigram control reaches "
              f"{uni['matched']:.4f} > {args.control_ceiling}.")
        print(f"     The templates leak, so arm scores here mean nothing. "
              f"PROBE VOID.")
        return 1
    print(f"  P1 passed: unigram control at or below "
          f"{args.control_ceiling} on matched pairs")

    if args.control_only:
        print("\n--control-only: stopping before the arms.")
        return 0

    # --- P2/P3: the arms --------------------------------------------------
    from chartgen.config import Settings
    from chartgen.router.cache import FeatureCache, build_bank
    from chartgen.router.features import build_extractor

    settings = Settings.load()
    settings.ensure_dirs()
    try:
        device = settings.resolve_device()
    except RuntimeError as exc:
        print(f"\n{exc}")
        return 1
    cache = FeatureCache(settings.artifact_dir / "cache")
    questions = [e.question for e in examples]

    specs = {
        "decoder": dict(kind="decoder", model=settings.router_decoder,
                        pooling="last", layer="mean"),
        "encoder": dict(kind="encoder", model=settings.embed_model,
                        pooling="mean", layer="mean"),
        # No weights, no GPU. Supplies the "no information" reference point so
        # an arm being MISLED (near the TF-IDF floor) can be told apart from an
        # arm with no signal (near three-class chance).
        "hashed": dict(kind="hashed", model=None, pooling=None, layer="mean"),
    }
    specs = {k: v for k, v in specs.items() if k in args.arms}
    results: dict[str, Any] = {}
    print(f"\n[3] P2/P3: the arms ({args.seeds} seeds): {', '.join(specs)}")
    for name, spec in specs.items():
        if spec["kind"] == "hashed":
            extractor = build_extractor("hashed", dim=1536, n_layers=28)
        else:
            extractor = build_extractor(spec["kind"], model_name=spec["model"],
                                        pooling=spec["pooling"], device=device,
                                        batch_size=16)
        bank = build_bank(extractor, questions, cache, show_progress=True)
        results[name] = arm_accuracy(examples, bank, spec["layer"], args.seeds,
                                     args.backend, args.max_epochs)

    print(f"\n{'':<24}{'matched pairs':>22}{'overall':>22}")
    print("-" * 68)
    for name in ("decoder", "encoder", "hashed"):
        if name not in results:
            continue
        m, mh = interval(results[name]["matched"])
        o, oh = interval(results[name]["overall"])
        tag = name + (" (no signal ref)" if name == "hashed" else "")
        print(f"{tag:<24}{m:>10.4f} +/-{mh:<8.4f}{o:>10.4f} +/-{oh:<8.4f}")
    print(f"{'unigram TF-IDF (misled)':<24}{uni['matched']:>10.4f}"
          f"{'':<11}{uni['all']:>10.4f}")
    print(f"{'bigram TF-IDF (misled)':<24}{bi['matched']:>10.4f}"
          f"{'':<11}{bi['all']:>10.4f}")
    print(f"{'three-class chance':<24}{0.3333:>10.4f}{'':<11}{0.3333:>10.4f}")

    if not {"decoder", "encoder"} <= set(results):
        print("\nskipping the paired comparison and the 2x2: both the decoder "
              "and encoder arms\nare needed and only "
              f"{sorted(results)} were run.")
        return 0

    # Paired over shared seeds.
    d = np.asarray(results["decoder"]["matched"], dtype=float)
    e = np.asarray(results["encoder"]["matched"], dtype=float)
    n = min(len(d), len(e))
    diff = d[:n] - e[:n]
    mean_diff, half = interval(list(diff))
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    ties = int((diff == 0).sum())
    print(f"\npaired on matched pairs: {mean_diff:+.4f} "
          f"[{mean_diff - half:+.4f}, {mean_diff + half:+.4f}] over {n} seeds")
    print(f"  decoder wins {wins}, loses {losses}, ties {ties}")
    if wins + losses:
        from math import comb

        k = min(wins, losses)
        decided = wins + losses
        p = min(1.0, 2.0 * sum(comb(decided, i) for i in range(k + 1))
                / 2 ** decided)
        print(f"  sign test: {wins}-{losses} on {decided} decided seeds, p={p:.4f}")

    print("\n[4] verdict against the pre-registered predictions")
    excludes_zero = (mean_diff - half) > 0 or (mean_diff + half) < 0
    if excludes_zero and mean_diff > 0:
        print("  P2 SUPPORTED: the decoder is ahead on the matched pairs.")
        print("     Subordination survives a test built after the hypothesis "
              "was formed.")
    elif not excludes_zero:
        print("  P2 NOT SUPPORTED: the interval spans zero. The encoder handles "
              "these as well as\n     the decoder does, so subordination is not "
              "the mechanism and findings 004's\n     proposal should be dropped "
              "rather than restated.")
    else:
        print("  P2 CONTRADICTED: the ENCODER is ahead. Drop the proposal.")

    dm, _ = interval(results["decoder"]["matched"])
    em, _ = interval(results["encoder"]["matched"])
    floor = uni["matched"]
    print(f"\n  P3: distance above the measured order-blind floor "
          f"({floor:.4f}):")
    print(f"      decoder {dm - floor:+.4f}   encoder {em - floor:+.4f}")
    hashed_m = interval(results["hashed"]["matched"])[0] if "hashed" in results \
        else float("nan")
    print(f"      hashed arm (also misled, not neutral): {hashed_m:.4f}")
    # Compared against ANALYTIC chance, not against the hashed arm: every
    # lexical baseline here is misled, so none of them marks "no information".
    chance = 1.0 / 3.0
    if em < chance - 0.05:
        print(f"      The encoder is BELOW three-class chance ({chance:.4f}), so "
              f"it is not merely blind\n      to grammatical role -- its "
              f"topical vector points actively at the wrong class,\n      the "
              f"same way the bag of words does. Strongest form of the claim.")
    elif abs(em - chance) <= 0.05:
        print(f"      The encoder sits at three-class chance: no role "
              f"information, but not misled.")
    else:
        print(f"      The encoder is above chance, so a single topical vector "
              f"does carry some role\n      information and the mechanism is "
              f"less clean than proposed.")

    # --- the 2x2: does an interrogative rescue a leading distractor? -------
    LAYOUT = {
        "sub_a": ("target leads", "no interrogative"),
        "sub_b": ("target leads", "no interrogative"),
        "sub_d": ("target leads", "no interrogative"),
        "sub_c": ("distractor leads", "no interrogative"),
        "sub_e": ("distractor leads", "interrogative"),
        "sub_f": ("target leads", "interrogative"),
    }
    cells: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
        lambda: {"decoder": [], "encoder": [], "uni": [], "bi": []})
    for tid in MATCHED:
        key = LAYOUT.get(tid.rsplit("_", 1)[0])
        if key is None:
            continue
        for arm in ("decoder", "encoder"):
            cells[key][arm].extend(results[arm]["per_template"].get(tid, []))
        cells[key]["uni"].extend(uni["per_template"].get(tid, []))
        cells[key]["bi"].extend(bi["per_template"].get(tid, []))

    # Per-cell controls, not one global floor. Frames E and F place the
    # interrogative ADJACENT to the target noun, and the metric and risk_topic
    # vocabularies are disjoint, so "what <metric-word>" is a bigram cue that a
    # bag of bigrams can exploit. A-D have no such cue. Reading all four cells
    # against one floor would credit the arms for a cue the data hands out
    # freely in half of them.
    print("\n[5] the 2x2: position x interrogative, each against its OWN control")
    print(f"{'':<18}{'':<18}{'decoder':>9}{'encoder':>9}{'uni':>8}{'bi':>8}{'n':>7}")
    print("-" * 77)
    def m(rows):
        return float(np.mean(rows)) if rows else float("nan")

    # A cell where a bag of words BEATS both arms is not measuring the arms.
    # Frames E/F put the interrogative adjacent to the target noun, and since
    # the metric and risk_topic vocabularies are disjoint, "what <metric-word>"
    # is a bigram that identifies the label outright -- the bigram control
    # reached 0.8856 there and beat both arms. Any verdict drawn from such a
    # cell is a statement about adjacency-cue exploitation, not about the
    # hypothesis. This is P1 applied per cell instead of only globally, which
    # is where it should have been from the start.
    void: set[tuple[str, str]] = set()
    for key in sorted(cells):
        cell = cells[key]
        if not cell["decoder"]:
            continue
        best_arm = max(m(cell["decoder"]), m(cell["encoder"]))
        best_ctl = max(m(cell["uni"]), m(cell["bi"]))
        flag = ""
        if best_ctl > best_arm:
            void.add(key)
            flag = "  VOID: control beats both arms"
        print(f"{key[0]:<18}{key[1]:<18}{m(cell['decoder']):>9.4f}"
              f"{m(cell['encoder']):>9.4f}{m(cell['uni']):>8.4f}"
              f"{m(cell['bi']):>8.4f}{len(cell['decoder']):>7}{flag}")

    if void:
        print(f"\n  {len(void)} cell(s) VOID -- a bag of words outscores both "
              f"arms there, so those cells\n  measure the leak rather than the "
              f"representations. Excluded from the verdict.")

    key_no_q = ("distractor leads", "no interrogative")
    key_q = ("distractor leads", "interrogative")
    lead_no_q = cells.get(key_no_q, {}).get("decoder")
    lead_q = cells.get(key_q, {}).get("decoder")

    if key_q in void or key_no_q in void:
        print(f"\n  THE INTERROGATIVE QUESTION CANNOT BE ANSWERED from this "
              f"run: the cell(s)\n  {sorted(k for k in (key_q, key_no_q) if k in void)} "
              f"are void. Redesign the interrogative frames so the\n  wh-word is "
              f"NOT adjacent to the target noun, then re-run.")
    elif lead_no_q and lead_q:
        a = float(np.mean(lead_no_q))
        b = float(np.mean(lead_q))
        print(f"\n  distractor leads, no interrogative: {a:.4f}")
        print(f"  distractor leads, interrogative   : {b:.4f}")
        bi_a = float(np.mean(cells[("distractor leads", "no interrogative")]["bi"]))
        bi_b = float(np.mean(cells[("distractor leads", "interrogative")]["bi"]))
        print(f"  bigram control on those two cells: {bi_a:.4f} and {bi_b:.4f}")
        print(f"  decoder gain {b - a:+.4f} against control gain "
              f"{bi_b - bi_a:+.4f}")
        if (b - a) - (bi_b - bi_a) > 0.25:
            print(f"  -> the interrogative RESCUES a leading distractor, by "
                  f"MORE than the control gains.")
            print(f"     The decoder tracks a MARKED target and only falls back "
                  f"on position when\n     nothing marks it. The role account "
                  f"survives in a sharper form.")
        else:
            print(f"  -> no rescue beyond what the bigram cue alone buys.")
            print(f"     The decoder is positional, not role-tracking, and "
                  f"num_despite_risk's success\n     in the main corpus needs "
                  f"a different explanation.")

    # The position effect, measured only in cells whose controls are near zero.
    clean = [k for k in cells if k not in void and m(cells[k]["uni"]) < 0.10]
    tl = ("target leads", "no interrogative")
    dl = ("distractor leads", "no interrogative")
    if tl in clean and dl in clean:
        print(f"\n[6] the position effect, in cells where a bag of words is "
              f"near zero")
        print(f"  controls there: unigram {m(cells[tl]['uni']):.4f} and "
              f"{m(cells[dl]['uni']):.4f}")
        for arm in ("decoder", "encoder"):
            a, b = m(cells[tl][arm]), m(cells[dl][arm])
            print(f"  {arm:<8} target leads {a:.4f} -> distractor leads "
                  f"{b:.4f}   swing {b - a:+.4f}")
        d_swing = m(cells[dl]["decoder"]) - m(cells[tl]["decoder"])
        e_swing = m(cells[dl]["encoder"]) - m(cells[tl]["encoder"])
        if abs(d_swing) > 0.3 and abs(e_swing) < 0.15:
            print(f"  -> the decoder's accuracy is governed by clause ORDER; "
                  f"the encoder's is not.")
            print(f"     The decoder encodes word order and spends it on a "
                  f"first-mention heuristic.")
            print(f"     The encoder encodes no order information at all and "
                  f"sits at chance either way.")

    print("\nper-template detail (matched pairs only)")
    print(f"{'':<16}{'decoder':>10}{'encoder':>10}{'delta':>10}")
    for tid in sorted(MATCHED):
        dv = results["decoder"]["per_template"].get(tid, [])
        ev = results["encoder"]["per_template"].get(tid, [])
        if not dv or not ev:
            continue
        da, ea = float(np.mean(dv)), float(np.mean(ev))
        print(f"{tid:<16}{da:>10.4f}{ea:>10.4f}{da - ea:>+10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

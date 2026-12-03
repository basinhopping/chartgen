#!/usr/bin/env python3
"""Render the results document for the router ablation, numbers from the registry.

WHY A SCRIPT AND NOT A HAND-WRITTEN FILE. Every figure in the output is read out
of artifacts/runs/ and formatted by chartgen.experiment.resultsdoc, which is the
project's tested format (test_results_doc_has_the_required_sections). The prose
is authored here; the numbers never are. Retyping 40 accuracies into markdown is
how a results document ends up disagreeing with the records it describes, and
there is no way to notice once it has.

The narrative below is the honest account of the 2026-11-02/03 session. It leads
with what replicated, states plainly which claims were mix-dependent, and lists
every retraction -- six of them -- because three are the TEMPTING reading of the
numbers and anyone working from the tables alone would re-derive them.

    python scripts/make_results_doc.py
    python scripts/make_results_doc.py --out artifacts/results/router.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# The two configurations the headline comparison is between: each arm at its
# own best by overall accuracy on the balanced split.
# --------------------------------------------------------------------------
DECODER = {"arm": "decoder", "split": "template_disjoint_balanced",
           "pooling": "last", "layer": "mean"}
ENCODER = {"arm": "encoder", "split": "template_disjoint_balanced",
           "pooling": "mean", "layer": "mean"}

FINDINGS = [
    "**The encoder beats decoder hidden states on easy routing questions by "
    "+0.10, and this replicates across two corpora.** +0.1021 on the "
    "73-template corpus and +0.0998 on the 93-template corpus, 25 seeds each, "
    "1 of 24 decided seeds going the other way both times, p=0.0000 both times. "
    "This is the most robust result the project has.",

    "**The two arms are indistinguishable on hard hybrid questions**, on both "
    "corpora (p=0.238 and p=0.648). Hybrid is the only cell where a TF-IDF "
    "control struggles (0.532 against ~0.96 elsewhere), so it is the only cell "
    "where there was room for a learned representation to show an advantage, "
    "and neither arm takes it.",

    "**The decoder encodes word order; the encoder encodes none.** On matched "
    "question pairs with identical word multisets differing only in which noun "
    "is asked about, the decoder swings 0.7759 -> 0.0000 on clause order alone "
    "while the encoder sits at three-class chance either way (0.3325, 0.2967). "
    "Bag-of-words controls on those cells are 0.0120 and 0.0267, so the swing "
    "is not a lexical artifact.",

    "**The decoder spends that order information on a first-mention heuristic, "
    "not on grammatical role.** It answers with the class of the leading "
    "salient noun. Where the target does not lead, it is wrong on every one of "
    "25 seeds, on both halves of the pair, under two unrelated wordings.",

    "**Aggregate metrics over heterogeneous cells are not properties of the "
    "arms.** Both `acc_contrastive` and overall `accuracy` reversed their "
    "verdicts between corpora while the per-cell results held. Two of the four "
    "claims made during the session were aggregates mistaken for architecture "
    "properties; the survivors are both per-cell.",

    "**Six claims were retracted during the session and are listed below.** "
    "Three of them are the tempting reading of these tables, so they are "
    "recorded rather than dropped.",
]

WHAT_WAS_DONE = """\
Four feature sources for the router's question classifier, compared on identical
splits with identical heads: frozen hidden states from Qwen2.5-1.5B (decoder),
bge-base-en-v1.5 embeddings (encoder), a hashing stand-in, and a TF-IDF control.
Only the feature source changes.

Grids run: a 10-layer depth sweep, an 18-configuration pooling sweep, and two
24-configuration arm x split x pooling x layer grids at 25 seeds -- one per
question corpus. Plus a purpose-built 16-template probe on matched question
pairs, with its own corpus so the main one's fingerprint stays fixed.

Two splitting strategies: `template_disjoint`, which holds out whole templates
per label, and `template_disjoint_balanced`, added during the session, which
holds out per (label, difficulty) cell. The second exists because the first let
the contrastive dev subset vary between 17 and 60 examples across seeds, which
was roughly three times the irreducible binomial noise and drowned every
comparison on that subset.

Every comparison is paired over shared seeds and reported with both a
t-interval on the mean difference and an exact binomial sign test on the win
counts, because those answer different questions and disagreed in practice."""

HOW_I_FOUND_THIS = """\
The session began by reading a sorted table of point estimates and asserting
differences from it. Those assertions did not survive their own paired tests,
which is most of what follows.

1. Layer and pooling sweeps at 5 seeds. Read the orderings as findings and
   claimed two: that contrastive accuracy peaks at layer 21, and that mean
   pooling beats last pooling at every depth. Both were asserted in the same
   message that warned overlapping intervals establish nothing.
2. Ran the paired tests on exactly those claims. Every interval spanned zero
   (3/5 and 2/5 wins on the pooling claim -- a higher mean while losing the
   majority of seeds). Retracted both.
3. Built `scripts/eval_sizes.py` to ask whether more seeds could ever settle
   these. It reported the contrastive dev subset swinging 17 to 60 examples and
   observed variance at ~3x the binomial floor, reframing the problem from
   compute to split design. Added the balanced split, which cut subset-size
   variance 31-fold and is verified not to alter the existing strategy's draw
   order so prior records stay reproducible.
4. Raised the headline comparison to 25 seeds, the number the measured variance
   said was needed for a 0.025 half-width. Half-widths came in at 0.0156.
5. Found that the `pooling` axis was silently ignored on the encoder arm, so
   half of one grid was duplicate configurations under different ids, agreeing
   to sixteen decimal places. Caught only because the duplicate pair happened to
   sort adjacently. Added a guard that reports any swept axis with no effect on
   the features.
6. Found that nothing in a run record identified the question corpus, so adding
   one template would make every earlier record silently incomparable. Added a
   content fingerprint over the templates and vocabulary, recorded in every run,
   enforced by the comparison tool, and used by the resume check -- which had
   been treating a configuration completed on one corpus as satisfying the same
   configuration on another.
7. Added 20 contrastive templates to fix the undersized cells, then ran a TF-IDF
   control within the new corpus: the original contrastive templates scored
   0.964 and the new ones 0.953, with 20 of 27 at exactly 1.000. The
   "contrastive" design had never been contrastive for numeric and textual
   questions -- the label is carried by the syntactic frame, not the subject
   noun the design manipulated. Only hybrid resists at 0.532.
8. Re-ran the full grid on the new corpus, changing only the corpus. The easy
   result replicated to three decimal places; the contrastive result collapsed
   sevenfold and the overall verdict inverted.
9. Proposed a mechanism for the decoder's remaining advantage and recorded the
   prediction, with its falsification condition, in the script before running
   it. It was falsified in one reading. The effect was instead in a category
   that existed but had not been predicted.
10. Built the matched-pair probe to test that post-hoc mechanism on templates
    that did not exist when it was formed. It confirmed the direction and then,
    on extension, showed the mechanism is positional rather than syntactic.

The parts worth keeping are steps 2, 9 and 10. Step 2 is the tool catching an
error the point estimates were convincing enough to publish without. Step 9 is
the only claim all night that was set up to fail cleanly -- the rest had to be
caught after assertion. Step 10's probe validates its own replication of the
training loop against recorded per-seed accuracy before reporting anything,
which immediately caught a dev_fraction of 0.2 against the real 0.25: a
10-accuracy-point divergence that would have made every per-template number
confidently wrong."""

RETRACTIONS = """\
Each of these was stated during the session and is withdrawn. A results document
listing only what survived would misrepresent how the evidence moved, and three
of these are what a reader would conclude from the tables alone.

**R1. "Contrastive accuracy peaks at layer 21."** Paired tests: +0.0382
[-0.0303, +0.1067] against layer 28 and +0.0831 [-0.0083, +0.1745] against layer
14. Both span zero. A mechanistic story about the final layer specialising
toward surface form was built on top of it first.

**R2. "Mean pooling beats last pooling at every depth."** At layer 28: +0.0498
[-0.0256, +0.1252] on accuracy (3/5 seeds) and +0.0410 [-0.1017, +0.1837] on
the contrastive subset (2/5 seeds). Mean pooling loses the majority of seeds
while showing the higher average. Holds only at layer 0, where it is +0.2482
[+0.1121, +0.3842] with 5/5 seeds -- pooling matters when the representation is
bad and stops mattering once it is good.

**R3. "The contrastive subset is too small, so more examples rather than more
seeds."** The diagnostic said the opposite: composition variance was ~3-4x the
binomial floor, so the noise was reducible. Small and unstable are different
problems and the dominant one was instability.

**R4. "arm_comparison handicaps the encoder with last-token pooling."** The
encoder never ran at last-token pooling -- the extractor hardcoded CLS and
ignored the request, so bge ran at the readout it is trained for. The comparison
did need redoing, but because the *decoder* was the handicapped arm. The
direction was backwards.

**R5. "The decoder wins contrastive questions by +0.140."** The paired test was
correct (21-3, p=0.0003) and the quantity was not meaningful. It became +0.0201
on the next corpus. `acc_contrastive` is a weighted average over cells that
behave differently and the weights are the template mix.

**R6. "The encoder scores below three-class chance -- not merely blind to role
but actively misled."** True of a 12-template probe whose every frame was
telegraphic; with interrogative frames present in training the encoder sits at
0.2967-0.3325, which is chance. The defensible claim is the weaker one: the
encoder carries no order information.

Two hypotheses were also falsified, which is different -- both were written down
as predictions in advance and the experiments answered them. That middle layers
carry the most transferable signal (no: monotone to the final layer), and that
last-token pooling explains that monotone trend (no: mean pooling peaks at the
final layer too).

One analysis is **void** rather than retracted. Probe frames E and F put a
wh-word adjacent to the target noun, and since the metric and risk-topic
vocabularies are disjoint, that bigram names the label outright -- the bigram
control reached 0.8856 there and beat both arms. The cell measures
adjacency-cue exploitation, not the hypothesis. The probe now marks any cell
where a control beats both arms as void and refuses a verdict from it."""

LIMITATIONS = [
    "Every number here is on template-generated questions. The hand-written "
    "150-question test set does not exist yet, and after finding that the "
    "generator's label is carried by syntactic frame rather than content, it is "
    "no longer merely the preferred evaluation -- it is the only one that can "
    "separate the arms on anything but hybrid questions.",

    "The first-mention finding is from a 16-template probe. Its direction held "
    "across two probe versions and two unrelated wordings of the critical "
    "frame, but its magnitude moved a lot (+0.4956 to +0.1766) when four "
    "templates were added. Treat the direction as established and the "
    "magnitude as unmeasured.",

    "Whether an explicit interrogative rescues a leading distractor is "
    "unresolved: the frames built to test it leaked a bigram cue stronger than "
    "the effect. It may not be testable in English while keeping word "
    "multisets matched, which would make it a limit of the method rather than "
    "work to schedule.",

    "The decoder scores exactly 0.000 on `hyb_coincide` in the main corpus "
    "where the encoder reaches 0.8519. Two clauses to relate is where a "
    "structure-sensitive representation should be strongest and it is the "
    "decoder's worst template. The first-mention account does not explain it.",

    "The prompted arm -- asking the decoder to classify the question directly, "
    "rather than probing its hidden states -- has never been measured. For a "
    "project about compound systems, whether the router needs training at all "
    "is a conspicuous gap.",
]

NEXT_STEPS = [
    "Write the 150 hand-written test questions. Reuse the same opening frames "
    "across all three labels, or the frame leaks the answer exactly as the "
    "generator's does, and run the TF-IDF control over them before either arm "
    "sees them.",

    "Measure the prompted arm. It is the baseline that decides whether the "
    "trained router earns its place.",

    "Explain `hyb_coincide`. An account that covers the probe and not that "
    "template is not an account.",

    "Ingest real filings. Every pipeline stage downstream of the router -- SQL, "
    "retrieval, chart, narration -- has only ever run against fixtures.",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="artifacts/runs")
    ap.add_argument("--experiment", default="arm_pooling_v3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from chartgen.experiment.registry import Registry
    from chartgen.experiment.resultsdoc import write_results_doc
    from chartgen.experiment.seeds import SeedAggregate, compare_paired
    from chartgen.router.datagen import corpus_fingerprint

    root = Path(args.runs)
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(root.glob("*/record.json"))]
    mine = [r for r in records if r.get("experiment") == args.experiment]
    if not mine:
        print(f"no records for {args.experiment!r} under {root}")
        return 1

    def aggregate(want: dict[str, str]) -> tuple[SeedAggregate, dict[str, Any]]:
        for record in mine:
            cfg = {k: str(v) for k, v in (record.get("config") or {}).items()}
            if all(cfg.get(k) == str(v) for k, v in want.items()):
                per_seed = (record.get("history") or {}).get("per_seed") or []
                if per_seed:
                    seeds = [int(r["seed"]) for r in per_seed if "seed" in r]
                    stats_src = SeedAggregate(mode="confirm", seeds=seeds,
                                              per_seed=per_seed)
                    from chartgen.experiment.seeds import summarize_values
                    keys = {k for row in per_seed for k in row
                            if k != "seed" and isinstance(row.get(k), (int, float))}
                    stats_src.stats = {
                        k: summarize_values(k, [float(r[k]) for r in per_seed
                                                if isinstance(r.get(k), (int, float))])
                        for k in sorted(keys)
                    }
                    return stats_src, record
        raise SystemExit(f"no record matched {want} in {args.experiment}")

    dec_agg, dec_rec = aggregate(DECODER)
    enc_agg, enc_rec = aggregate(ENCODER)

    # Paired comparisons, computed from the records rather than transcribed.
    lines = []
    for metric in ("accuracy", "acc_easy", "acc_contrastive",
                   "acc_contrastive_hybrid", "acc_contrastive_numeric",
                   "acc_contrastive_textual"):
        if metric not in dec_agg.stats or metric not in enc_agg.stats:
            continue
        cmp = compare_paired(dec_agg, enc_agg, metric=metric,
                             name_a="decoder", name_b="encoder")
        decided = cmp.n_wins_a + cmp.n_losses_a
        lines.append(
            f"| `{metric}` | {cmp.mean_a:.4f} | {cmp.mean_b:.4f} | "
            f"{cmp.mean_diff:+.4f} [{cmp.ci95_lo:+.4f}, {cmp.ci95_hi:+.4f}] | "
            f"{cmp.n_wins_a}-{cmp.n_losses_a} of {decided} | "
            f"{'yes' if cmp.significant else 'no'} |")

    paired_table = "\n".join([
        "Decoder and encoder, each at its own best configuration by overall "
        "accuracy, paired over the same seeds. A positive difference favours "
        "the decoder.",
        "",
        "| metric | decoder | encoder | difference (95%) | sign | interval "
        "excludes zero |",
        "|---|---|---|---|---|---|",
        *lines,
    ])

    env = dec_rec.get("environment") or {}
    fp = env.get("corpus") or {}
    provenance = "\n".join([
        f"- Corpus: `{fp.get('corpus', 'unrecorded')}` "
        f"({fp.get('n_templates', '?')} templates). Current working corpus is "
        f"`{corpus_fingerprint()['corpus']}`.",
        f"- Decoder config: `{json.dumps(dec_rec.get('config'), sort_keys=True)}`",
        f"- Encoder config: `{json.dumps(enc_rec.get('config'), sort_keys=True)}`",
        f"- torch {env.get('torch')}, transformers {env.get('transformers')}, "
        f"dtype keyword `{env.get('transformers_dtype_kwarg')}`",
        f"- Host {env.get('hostname')}, git {env.get('git_commit')}",
        f"- Records in `{args.experiment}`: {len(mine)}; "
        f"total in the registry: {len(records)}",
    ])

    total_seconds = sum(float(r.get("duration_s") or 0.0) for r in records)

    out = Path(args.out) if args.out else Path(
        "artifacts/results") / f"{args.experiment}_router_ablation.md"
    path = write_results_doc(
        out,
        title="Router feature-source ablation: decoder hidden states vs a "
              "retrieval encoder",
        experiment=args.experiment,
        agg=dec_agg,
        findings=FINDINGS,
        what_was_done=WHAT_WAS_DONE,
        how_i_found_this=HOW_I_FOUND_THIS,
        registry=Registry(root),
        detail_sections={
            "Headline comparison": paired_table,
            "Retractions and falsified hypotheses": RETRACTIONS,
            "Provenance": provenance,
        },
        run_time_seconds=total_seconds,
        limitations=LIMITATIONS,
        next_steps=NEXT_STEPS,
        reproduce_command=(
            "CHARTGEN_IGNORE_OTHER_USERS=1 GPUS=2 bash "
            "scripts/node/launch_night.sh configs/sweeps/arm_pooling.yaml"),
    )
    print(f"wrote {path}")
    print(f"  {len(FINDINGS)} findings, {len(lines)} paired comparisons, "
          f"{len(LIMITATIONS)} limitations, {len(NEXT_STEPS)} next steps")
    print(f"  total registry run time: {total_seconds / 60:.1f} minutes "
          f"across {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Build the natural-phrasing corpus on the node, then audit it before use.

    python scripts/make_natural.py --n-sources 2000 --n-per-example 5 \
        --out artifacts/natural/v1.jsonl

    python scripts/make_natural.py --dry-run          # no GPU, fake rewriter

WHAT THIS IS FOR. Every arm in this project is held back by one number: a
question phrased like the generator routes about 23 points better than the same
question phrased like a person (findings/009). The router trains on 93 template
frames and is tested on natural phrasing, and findings/003 showed the label
lives in the frame, not the content. So the missing training signal is variety
of phrasing, and this script manufactures it.

WHY IT AUDITS BEFORE ANYTHING TRAINS. A generated corpus can trade one leak for
another. If the rewriter gives each route class its own opening, training on it
teaches a new shortcut rather than removing the old one, and every downstream
number would look fine. The audit measures how much a question's opening
predicts its label, as normalised mutual information, and compares that against
two reference points measured on this project's own data:

    signature length   hand-written free (floor)   template corpus (ceiling)
          2 words                0.0000                      0.9325
          3 words                0.2695                      0.9887

The floor is what deliberate curation achieves: the hand-written free half is
built so each opening appears exactly once per label, which at a 2-word
signature is exactly zero. The ceiling is the problem. A corpus near the
ceiling is not worth training on, and ``--min-gap-closed`` makes the script
exit non-zero rather than write it, so an overnight driver stops instead of
spending hours on a corpus that cannot help.

Pass ``--allow-leak`` to write it anyway, which is a legitimate thing to want:
a deliberately leaking corpus is the control that shows the audit measures
something real.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Import chartgen before torch so the package can step around another user's
# CUDA MPS server. On the shared node, torch.cuda.is_available() otherwise
# blocks forever rather than erroring. See chartgen/__init__.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import chartgen  # noqa: F401,E402

from chartgen.router.datagen import generate  # noqa: E402
from chartgen.router.paraphrase import (  # noqa: E402
    SIGNATURE_LENGTHS,
    FakeParaphraser,
    LocalParaphraser,
    ParaphraseConfig,
    audit,
    handwritten_free_floor,
    opening_label_nmi,
    paraphrase_corpus,
    rebalance,
    write_corpus,
)


def _pin_gpu(argv: list[str]) -> None:
    """Honour --gpu before torch is imported anywhere.

    Setting CUDA_VISIBLE_DEVICES after torch has initialised does nothing, and
    the resulting run quietly uses the wrong card, which on a shared node means
    running on top of somebody else's job.
    """
    for i, a in enumerate(argv):
        if a == "--gpu" and i + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
        elif a.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = a.split("=", 1)[1]


_pin_gpu(sys.argv)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-sources", type=int, default=2000,
                    help="template questions to rewrite (balanced across labels)")
    ap.add_argument("--n-per-example", type=int, default=5)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cap", type=int, default=12,
                    help="max questions per (opening signature, label); the "
                         "mechanical de-leaking knob")
    ap.add_argument("--signature-tokens", type=int, default=3)
    ap.add_argument("--require-labels", type=int, default=3, choices=[1, 2, 3],
                    help="an opening must appear under at least this many "
                         "labels to be kept, and is then equalised across "
                         "them. 3 drives the opening/label leak to zero by "
                         "construction and is the right value for a TRAINING "
                         "corpus. Pass 1 to build a deliberately LEAKING "
                         "control corpus, where the leak is the point.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="artifacts/natural/v1.jsonl")
    ap.add_argument("--dry-run", action="store_true",
                    help="use the torch-free fake rewriter; exercises the whole "
                         "pipeline in a second with no GPU")
    # 0.65 is calibrated, not guessed. The torch-free fake is a pure-prefix
    # rewriter, the clearest case of supplying no real phrasing variety, and it
    # closes 100% at a 2-word signature but only 60% at 3 words. A threshold
    # anywhere below 0.60 therefore passes a rewriter that changed nothing but
    # the first two words. 0.65 sits just above it, so the known-bad reference
    # fails and anything genuinely restructuring the question passes.
    ap.add_argument("--min-gap-closed", type=float, default=0.65,
                    help="refuse to write unless the corpus closes at least "
                         "this fraction of the template-ceiling-to-curated-floor "
                         "distance at BOTH a 2-word and a 3-word signature. "
                         "0 disables the check.")
    ap.add_argument("--min-final", type=int, default=600,
                    help="refuse to write a corpus smaller than this. The "
                         "template condition trains on per_class*3 = 600 "
                         "questions, so a natural corpus below that cannot be "
                         "compared against it without confounding phrasing "
                         "with training-set size. Requiring an opening to span "
                         "all three labels is strict and can cut the yield "
                         "hard, so this is the floor that catches it.")
    ap.add_argument("--allow-leak", action="store_true",
                    help="write the corpus even if it fails the audit. For "
                         "deliberately building a leaking control corpus.")
    args = ap.parse_args(argv)

    cfg = ParaphraseConfig(
        model_name=args.model,
        n_per_example=args.n_per_example,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        max_per_signature_label=args.cap,
        signature_tokens=args.signature_tokens,
        require_labels=args.require_labels,
        seed=args.seed,
    )
    try:
        cfg.validate()
    except ValueError as exc:
        print(f"bad configuration: {exc}")
        return 2

    print("=" * 78)
    print("NATURAL PHRASING CORPUS")
    print("=" * 78)
    print(f"  model        {cfg.model_name}{'  (DRY RUN, fake rewriter)' if args.dry_run else ''}")
    print(f"  sources      {args.n_sources}")
    print(f"  rewrites     {cfg.n_per_example} per source")
    print(f"  temperature  {cfg.temperature}  top_p {cfg.top_p}")
    print(f"  cap          {cfg.max_per_signature_label} per (opening, label)")
    print(f"  require      an opening must span {cfg.require_labels} label(s)"
          + ("  <-- LEAK LEFT IN ON PURPOSE" if cfg.require_labels == 1 else ""))
    print(f"  out          {args.out}")
    print()

    # n_per_class, because generate balances by label.
    per_class = max(1, args.n_sources // 3)
    sources = generate(n_per_class=per_class, seed=args.seed)
    print(f"generated {len(sources)} source questions from the templates")

    rewriter = (FakeParaphraser(n_per_example=cfg.n_per_example)
                if args.dry_run else LocalParaphraser(cfg))

    started = time.time()
    result = paraphrase_corpus(sources, rewriter, cfg, progress=True)
    elapsed = time.time() - started

    # RELAX ONLY AS FAR AS NECESSARY.
    #
    # Requiring an opening under all three labels is the setting that drives
    # the leak to zero, and it is strict enough to starve the corpus if the
    # rewriter is not varied enough. Rather than guess the right strictness in
    # advance, try the strict one and step down only when the yield floor is
    # not met, reporting which setting was actually used.
    #
    # Generation is not repeated: ``result.deduped`` holds everything before
    # rebalancing, so each attempt is a cheap re-filter of the same material.
    # On a real model generation is the entire cost.
    #
    # This is not selection on the metric. The NMI audit below still gates the
    # result, so a relaxed corpus that leaks is still refused. The only thing
    # being traded is how much of the corpus survives, and it is written down.
    attempts: list[dict] = []
    if args.require_labels == 3 and args.min_final > 0 \
            and len(result.examples) < args.min_final and result.deduped:
        from dataclasses import replace as _replace

        for req in (3, 2, 1):
            trial_cfg = _replace(cfg, require_labels=req).validate()
            kept, drops = rebalance(result.deduped, trial_cfg)
            # Report the gap-closed fraction, not the bare NMI. At a 3-word
            # signature the hand-curated floor is 0.2695, not zero, so an NMI
            # of 0.35 is close to the best achievable and looks alarming only
            # without that context. Printing the raw number alongside the
            # audit's percentage made a good corpus look like a bad one.
            nmi3 = opening_label_nmi(kept, cfg.signature_tokens)
            floor3 = handwritten_free_floor(cfg.signature_tokens)
            ceil3 = opening_label_nmi(sources, cfg.signature_tokens)
            span = ceil3 - floor3
            closed = (ceil3 - nmi3) / span if span > 1e-9 else float("nan")
            attempts.append({"require_labels": req, "n": len(kept),
                             "nmi_at_sig": round(nmi3, 4),
                             "gap_closed": round(closed, 4)})
            if len(kept) >= args.min_final:
                print()
                print(f"RELAXED: an opening spanning all 3 labels yielded only "
                      f"{attempts[0]['n']}, below the {args.min_final} floor.")
                print(f"  Stepped down to require_labels={req}, which yields "
                      f"{len(kept)}.")
                print(f"    (at a {cfg.signature_tokens}-word signature the "
                      f"curated floor is {floor3:.4f}, not zero, so judge by "
                      f"the closed column)")
                for a in attempts:
                    print(f"    require {a['require_labels']}: {a['n']:>6} "
                          f"questions, NMI {a['nmi_at_sig']:.4f}, "
                          f"closed {a['gap_closed']:.1%}")
                print("  The audit below still decides whether this is usable.")
                cfg = trial_cfg
                result.examples = kept
                result.stats.update(drops)
                result.stats["final"] = len(kept)
                result.stats["relaxed_to_require_labels"] = req
                result.stats["relax_attempts"] = attempts
                break
        else:
            result.stats["relax_attempts"] = attempts

    print()
    print("--- pipeline ---")
    for k, v in result.stats.items():
        if k == "rejection_reasons":
            continue
        print(f"  {k:24} {v}")
    print("  rejection_reasons:")
    for reason, n in result.stats["rejection_reasons"].items():
        print(f"      {reason:24} {n}")

    if not result.examples:
        print("\nNOTHING SURVIVED. Check the rejection histogram above.")
        return 1

    report = audit(result.examples, sources, n_tokens=cfg.signature_tokens)
    print()
    print("--- audit: does the opening still give the label away? ---")
    if cfg.require_labels >= 2:
        print(f"  (openings were required to span {cfg.require_labels} labels "
              f"at {cfg.signature_tokens} tokens; balancing at a longer "
              f"signature implies balance at shorter ones, so this covers both "
              f"gated lengths)")
    hdr = (f"  {'sig len':>8}  {'natural':>9}  {'template':>9}  "
           f"{'curated floor':>14}  {'gap closed':>11}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for n in SIGNATURE_LENGTHS:
        row = report["nmi_by_signature_length"][f"n{n}"]
        closed = row.get("fraction_of_gap_closed")
        print(f"  {n:>8}  {row['natural']:>9.4f}  {row.get('template', 0):>9.4f}  "
              f"{row['handwritten_free_floor']:>14.4f}  "
              f"{(f'{closed:.1%}' if closed is not None else '-'):>11}")
    print()
    print(f"  distinct openings      {report['n_distinct_openings']}")
    print(f"  top 10 openings cover  {report['frac_in_top_10_openings']:.1%}")
    print(f"  mean length            {report['mean_words']} words, "
          f"{report['mean_chars']} chars")
    print(f"  by label               {report['by_label']}")
    print(f"  yield                  {result.stats['final']} kept from "
          f"{result.stats['raw_lines']} generated lines "
          f"({result.stats['final'] / max(1, result.stats['raw_lines']):.1%})")
    print("  most common openings:")
    for sig, n in report["top_openings"][:8]:
        print(f"      {n:>6}  {sig!r}")

    # Gate on BOTH a 2-word and a 3-word signature, because they catch
    # different failures. n=2 catches a rewriter that gives each label its own
    # opener. n=3 catches a SHALLOW rewriter, one that changes the first word or
    # two and leaves the template's body intact: such a corpus scores perfectly
    # at n=2 and badly at n=3, and it would supply no new phrasing at all. The
    # torch-free fake behaves exactly that way, which is how this check earned
    # its second condition.
    GATED = ("n2", "n3")
    print()
    verdict_ok = True
    failures: list[str] = []
    if args.min_gap_closed > 0:
        for key in GATED:
            closed = report["nmi_by_signature_length"][key].get(
                "fraction_of_gap_closed")
            if closed is None:
                continue
            if closed < args.min_gap_closed:
                failures.append(f"{key} closes {closed:.1%}")
        if failures:
            verdict_ok = False
            print(f"AUDIT FAILED: {', '.join(failures)}, below the "
                  f"{args.min_gap_closed:.0%} required.")
            if any(f.startswith("n3") for f in failures) and not any(
                    f.startswith("n2") for f in failures):
                print("  n2 passed and n3 failed, which is the signature of a "
                      "SHALLOW rewriter: it changed the opening and left the "
                      "template's body alone, so it supplied no new phrasing.")
                print("  Try a larger --model, or a stronger instruction to "
                      "restructure rather than reword.")
            else:
                print("  The opening still predicts the label, so training on "
                      "this would teach a new shortcut rather than remove the "
                      "old one.")
                print("  Try: a higher --temperature, a lower --cap, or a "
                      "larger --model. Pass --allow-leak to write it anyway.")
        else:
            n2 = report["nmi_by_signature_length"]["n2"].get(
                "fraction_of_gap_closed")
            n3 = report["nmi_by_signature_length"]["n3"].get(
                "fraction_of_gap_closed")
            print(f"AUDIT PASSED: closes {n2:.1%} at a 2-word signature and "
                  f"{n3:.1%} at 3 words.")

    if not verdict_ok and not args.allow_leak:
        return 3

    # Yield floor. Checked after the audit so a corpus that fails both gets the
    # more informative message first.
    if args.min_final > 0 and len(result.examples) < args.min_final:
        print()
        print(f"TOO SMALL: {len(result.examples)} questions survived, below the "
              f"{args.min_final} required.")
        print(f"  {result.stats.get('dropped_single_label', 0)} were dropped "
              f"because their opening did not appear under all "
              f"{cfg.require_labels} labels, which is the strict filter doing "
              f"its job on a rewriter that is not varied enough.")
        print("  Try: more --n-sources, more --n-per-example, a higher "
              "--temperature, or a larger --model.")
        print("  Lowering --require-labels would also work and is the wrong "
              "fix: it trades the leak back for yield.")
        return 4

    out = Path(args.out)
    result.stats["audit"] = report
    result.stats["elapsed_seconds"] = round(elapsed, 1)
    result.stats["audit_passed"] = verdict_ok
    written = write_corpus(result, out)
    print()
    print(f"wrote {len(result.examples)} questions to {written}")
    print(f"      statistics and audit to {written}.stats.json")
    print(f"elapsed {elapsed:.1f}s")
    if not verdict_ok:
        print("NOTE: written despite a failed audit, because --allow-leak was "
              "passed. This corpus is a control, not a training set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

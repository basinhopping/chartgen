#!/usr/bin/env python3
"""How big are the evaluation subsets, and what can they possibly resolve?

WHY THIS EXISTS. Every paired comparison on the contrastive subset came back
spanning zero, with a per-seed sd around 0.115 -- roughly twice the sd on
overall accuracy. Before spending compute on more seeds it is worth knowing
whether that noise is reducible at all. It is not, if the subset is simply too
small: an accuracy measured on N examples cannot move in steps finer than 1/N,
and its binomial sd at accuracy p is sqrt(p(1-p)/N) no matter how many seeds
you average. More seeds shrink the sd OF THE MEAN, but if the gap you are
chasing is smaller than the measurement granularity on a single split, the
honest fix is more evaluation examples, not more compute.

This prints, per split seed:
  * the dev subset sizes, which set the granularity
  * the binomial sd implied by those sizes at the observed accuracy
  * the observed per-seed sd, so the two can be compared

If observed >> binomial, the variance is coming from split composition (which
templates land in dev) and more seeds genuinely help. If observed ~= binomial,
the subset is the bottleneck and only more examples help.

    python scripts/eval_sizes.py
    python scripts/eval_sizes.py --per-class 400 --seeds 25
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter

from chartgen.router.datagen import generate, summarize
from chartgen.router.splits import make_split
from chartgen.router.train import ExperimentSpec


def binom_sd(p: float, n: int) -> float:
    """sd of an accuracy estimate on n examples, at true accuracy p."""
    if n <= 0:
        return float("nan")
    return math.sqrt(max(p * (1.0 - p), 0.0) / n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--split", default="template_disjoint",
                    choices=["template_disjoint", "random"])
    # Read from ExperimentSpec, never hardcoded. This defaulted to 0.2 while
    # every real run used 0.25, so the subset sizes and binomial floors reported
    # here described a split the experiments never used.
    ap.add_argument("--dev-fraction", type=float,
                    default=ExperimentSpec().dev_fraction)
    # Observed accuracies, used only to put the binomial sd at the right point
    # on the curve. Defaults are the measured values for the best decoder config.
    ap.add_argument("--p-overall", type=float, default=0.946)
    ap.add_argument("--p-easy", type=float, default=0.971)
    ap.add_argument("--p-contrastive", type=float, default=0.926)
    # Per-seed sds measured from the 5-seed paired tests, for comparison.
    ap.add_argument("--observed-sd-overall", type=float, default=0.0607)
    ap.add_argument("--observed-sd-contrastive", type=float, default=0.1150)
    args = ap.parse_args()

    examples = generate(args.per_class)
    print("FULL DATASET")
    print(json.dumps(summarize(examples), indent=2))

    print(f"\nDEV SUBSET SIZES ({args.split}, dev_fraction={args.dev_fraction})")
    header = f"{'seed':>5}  {'train':>6}  {'dev':>5}  {'easy':>5}  {'contrastive':>11}"
    print(header)
    print("-" * len(header))

    counts: dict[str, list[int]] = {"dev": [], "easy": [], "contrastive": []}
    for seed in range(args.seeds):
        split = make_split(examples, args.split, args.dev_fraction, seed)
        diff = Counter(e.difficulty for e in split.dev)
        n_dev = len(split.dev)
        n_easy = diff.get("easy", 0)
        n_con = diff.get("contrastive", 0)
        counts["dev"].append(n_dev)
        counts["easy"].append(n_easy)
        counts["contrastive"].append(n_con)
        print(f"{seed:>5}  {len(split.train):>6}  {n_dev:>5}  {n_easy:>5}  {n_con:>11}")

    def mean(xs: list[int]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    n_dev, n_easy, n_con = (mean(counts[k]) for k in ("dev", "easy", "contrastive"))

    print(f"\nMEASUREMENT GRANULARITY (mean subset size over {args.seeds} seeds)")
    for name, n, p in (("overall", n_dev, args.p_overall),
                       ("easy", n_easy, args.p_easy),
                       ("contrastive", n_con, args.p_contrastive)):
        step = 1.0 / n if n else float("nan")
        print(f"  {name:>11}: n={n:7.1f}   one example = {step:.4f} accuracy   "
              f"binomial sd at p={p:.3f} = {binom_sd(p, int(n)):.4f}")

    print("\nIS THE NOISE REDUCIBLE?")
    for name, n, p, obs in (
        ("overall", n_dev, args.p_overall, args.observed_sd_overall),
        ("contrastive", n_con, args.p_contrastive, args.observed_sd_contrastive),
    ):
        b = binom_sd(p, int(n))
        ratio = obs / b if b and not math.isnan(b) else float("nan")
        verdict = ("split composition dominates -> more seeds help"
                   if ratio > 1.5 else
                   "subset size dominates -> more EXAMPLES, not more seeds")
        print(f"  {name:>11}: observed sd {obs:.4f} vs binomial floor {b:.4f} "
              f"(ratio {ratio:.2f})\n{'':>15}{verdict}")

    print("\nSEEDS NEEDED to give a 95% interval of half-width 0.025")
    # t(n-1) depends on n, so iterate rather than solve in closed form.
    try:
        from statistics import NormalDist  # noqa: F401
        t_table = {4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093, 24: 2.064,
                   29: 2.045, 49: 2.010, 99: 1.984}
        for name, obs in (("overall", args.observed_sd_overall),
                          ("contrastive", args.observed_sd_contrastive)):
            need = None
            for n in (5, 10, 15, 20, 25, 30, 50, 100):
                t = t_table.get(n - 1, 1.96)
                if t * obs / math.sqrt(n) <= 0.025:
                    need = n
                    break
            print(f"  {name:>11}: {need if need else '>100'} seeds")
    except ImportError:
        pass

    print("\nNOTE: a subset whose binomial floor already exceeds the gap you are\n"
          "chasing cannot settle it at any seed count. Grow the subset instead.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

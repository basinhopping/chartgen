#!/usr/bin/env python
"""Route hand-written questions, and separate the frame from the question.

What this measures
------------------
``findings/003`` showed the generated corpus carries its label in the syntactic
frame: a TF-IDF control solves ~96% of "contrastive" questions, and a 4x larger
content vocabulary did not dent it. So accuracy on generated questions is partly
a measure of frame recognition, and the only honest way to find out how much is
to ask questions whose frames do *not* carry the label.

``chartgen.router.handwritten`` holds 36 questions in a 3x2 design: three route
labels by two phrasings. ``frame`` questions are built on the generator's own
openings. ``free`` questions are phrased naturally and, critically, built on six
openings that each appear once per label -- so the opening is uninformative and a
frame-recogniser is at chance on them.

The headline is the frame-minus-free accuracy gap, per arm, across seeds.

Two things that are reported and must not be collapsed
------------------------------------------------------
**Accuracy and confidence are different questions.** The pipeline abstains below
``clarify_threshold``, so a question routed correctly at 0.48 confidence still
produces a clarifying question rather than an answer. Both are reported, because
"the router is right" and "the system answers" are not the same claim.

**The control runs first and is reported alongside, never omitted.** If TF-IDF
matches an arm on the free questions, that arm has shown nothing on them. This
is the discipline findings/003 was written to enforce.

Seeds vary the *training* draw, not the question set, which is fixed by hand.
That is the right variance here: it asks how much the measured gap depends on
which generated examples the head happened to train on.

    python scripts/handwritten_probe.py --arms tfidf,hashed --seeds 5
    python scripts/handwritten_probe.py --arms tfidf,encoder --seeds 5
    python scripts/handwritten_probe.py --arms decoder --seeds 5 --gpu 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _pin_gpu(argv: list[str]) -> None:
    """Set CUDA_VISIBLE_DEVICES before torch is imported anywhere.

    ``config.resolve_device`` refuses to pick a GPU implicitly when several are
    visible, and torch snapshots the variable at import. Both reasons this runs
    first and from the raw argv rather than after argparse.
    """
    for i, token in enumerate(argv):
        if token == "--gpu" and i + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
            return
        if token.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = token.split("=", 1)[1]
            return


_pin_gpu(sys.argv[1:])

import numpy as np  # noqa: E402

from chartgen.config import Settings  # noqa: E402
from chartgen.router.handwritten import (  # noqa: E402
    QUESTIONS, design_summary, questions as hw_questions, split_summary,
)
from chartgen.router.labels import LABEL_NAMES  # noqa: E402

LABELS = ("numeric", "textual", "hybrid")
PHRASINGS = ("frame", "free")


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------
def _extractor_for(kind: str, settings: Settings, args: argparse.Namespace):
    """Build the feature extractor through the CLI's own factory.

    Deliberately routed through ``_build_extractor`` so the per-arm pooling
    defaults cannot drift from the experiments. Hardcoding ``pooling='cls'``
    here is precisely the bug that voided experiment ``arm_pooling`` once
    already.
    """
    from chartgen.cli import _build_extractor

    # ``--pooling`` matters as much as ``--layer`` and for the same reason. The
    # depth_decoder sweep on the generated corpus has mean pooling beating last
    # pooling at every layer measured, by roughly 3 points. But
    # ARM_DEFAULT_POOLING sends the decoder to "last", so a run given only a
    # pre-committed LAYER silently takes the worse pooling and reports the
    # decoder below what the pre-commitment actually chose. A pre-committed
    # configuration is (layer, pooling), so both have to be expressible here.
    #
    # None still means "let ARM_DEFAULT_POOLING decide", which keeps every
    # earlier invocation reproducible.
    shim = argparse.Namespace(
        arm=kind,
        pooling=getattr(args, "pooling_map", {}).get(kind) or None,
        # ``--model`` overrides the feature arm's checkpoint. Without it the
        # decoder always came from settings.router_decoder, so a model-scale
        # sweep was impossible through this script. The break run on
        # 2026-11-26 passed --model anyway, because I wrote the driver assuming
        # a flag that did not exist, and all six of its scale invocations died
        # on "unrecognized arguments" before touching a GPU.
        model=getattr(args, "model", "") or None,
        batch_size=args.batch_size,
        hashed_dim=1536,
        hashed_layers=28,
    )
    return _build_extractor(shim, settings)


def build_examples(args: argparse.Namespace, seed: int) -> list:
    """The training set for one seed, under the requested training condition.

    ``--train-on`` selects between three conditions, which together are the
    experiment the natural-phrasing corpus exists to run:

      ``template``  the status quo: 93 frames, which findings/003 showed carry
                    the label in their syntax rather than their content.
      ``both``      templates plus LLM-generated natural phrasing.
      ``natural``   natural phrasing only.

    All three are scored on the same held-out hand-written questions, so the
    comparison isolates what the router trained on. If training on natural
    phrasing narrows the +0.2315 frame/free gap, that is the finding. If it
    does not, the gap is a property of the task rather than of the training
    distribution, which is equally worth knowing and rules out the cheapest
    explanation.

    The natural corpus is read from disk rather than generated here. It costs
    GPU hours to build and is deliberately FIXED across seeds: regenerating it
    per seed would mean every seed trained on different questions, and the
    seed-to-seed variance would then mix corpus noise with split noise.
    """
    from chartgen.router.datagen import generate

    template = generate(n_per_class=args.per_class, seed=seed)
    condition = getattr(args, "train_on", "template")
    if condition == "template":
        return template

    from chartgen.router.paraphrase import mix, read_corpus

    path = getattr(args, "natural_corpus", "") or ""
    if not path:
        raise ValueError(
            f"--train-on {condition} needs --natural-corpus pointing at a "
            f"JSONL corpus built by scripts/make_natural.py"
        )
    natural = read_corpus(path)
    if not natural:
        raise ValueError(f"natural corpus {path} is empty")

    # Subsample the natural corpus per seed rather than using all of it, so
    # the comparison is not confounded by training-set SIZE. A condition that
    # trains on 6000 questions against one that trains on 600 would win on
    # volume alone and say nothing about phrasing.
    import random

    rng = random.Random(seed)
    target = len(template)
    pool = list(natural)
    rng.shuffle(pool)
    if condition == "natural":
        chosen = pool[:target]
        if len(chosen) < target:
            print(f"  note: natural corpus has {len(pool)} questions, fewer "
                  f"than the {target} the template condition uses; the "
                  f"comparison is confounded by size")
        return chosen
    # "both": half from each, so the total still matches the other conditions.
    half = target // 2
    return mix(template[:target - half], pool[:half], "both")


#: The question subset this run scores. Set once in ``main`` from
#: ``--handwritten-split`` and read everywhere else. A module-level holder
#: rather than an argument threaded through five functions, because the one
#: failure that matters here is two call sites disagreeing about which half is
#: being scored, and a single source makes that impossible.
ACTIVE: tuple = QUESTIONS


def set_active(split: str) -> tuple:
    """Fix the question subset for this run. Returns it."""
    global ACTIVE
    ACTIVE = tuple(hw_questions(split=split))
    if not ACTIVE:
        raise ValueError(f"no questions in split {split!r}")
    return ACTIVE


def _parse_layer(raw: str):
    return "mean" if raw == "mean" else int(raw)


POOLINGS = ("cls", "last", "mean")


def parse_layer_map(raw: str) -> tuple[dict[str, object], object | None]:
    """Parse ``--layer`` into (per-arm map, global default).

    Per-arm for the same reason as ``--pooling``, and this one crashed rather
    than degrading quietly. ``--arms tfidf,hashed,encoder,decoder --layer 26``
    applies 26 to every feature arm, and bge-base-en-v1.5 has 12 transformer
    layers, so the encoder raises IndexError. On 2026-11-18 the encoder and
    decoder were run in separate commands, so the combination was never
    exercised until an unattended run hit it.

    A bare value still applies to every arm, which keeps single-arm
    invocations like ``--arms tfidf,decoder --layer 26`` working exactly as
    before. ``decoder=26`` sets only the decoder and leaves the encoder at its
    own default, which findings/008 established is its FINAL layer: an
    encoder emits its sentence representation at the output, so -1 is right for
    it and wrong for a decoder.
    """
    per: dict[str, object] = {}
    default: object | None = None
    for part in (p.strip() for p in raw.split(",")):
        if not part:
            continue
        if "=" in part:
            arm, _, val = part.partition("=")
            per[arm.strip()] = _parse_layer(val.strip())
        else:
            if default is not None:
                raise ValueError(
                    f"--layer has two bare values; give at most one, or use "
                    f"arm=value pairs"
                )
            default = _parse_layer(part)
    return per, default


def parse_pooling(raw: str) -> dict[str, str]:
    """Parse ``--pooling`` into a per-arm map.

    Per-arm and not global, because a global value is almost always wrong here.
    The depth_decoder sweep says the decoder wants ``mean``, but the encoder is
    bge, which is trained with ``cls`` pooling and degrades under anything else
    (see the note on EncoderConfig.pooling). A single ``--pooling mean`` would
    therefore fix the decoder and handicap the encoder inside the same report,
    and the encoder would be reported below its real performance for a reason
    that has nothing to do with the encoder. That is the same shape of mistake
    as reading a decoder at an encoder's layer, which is what findings/008 was
    about.

    Accepts "decoder=mean" or "decoder=mean,hashed=last". A bare value is
    rejected rather than broadcast.
    """
    out: dict[str, str] = {}
    for part in (p.strip() for p in raw.split(",")):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f"--pooling takes arm=value pairs, got {part!r}. A bare value "
                f"would apply to every arm, which would force the encoder off "
                f"its trained cls pooling. Write e.g. 'decoder={part}'."
            )
        arm, _, pooling = part.partition("=")
        arm, pooling = arm.strip(), pooling.strip()
        if pooling not in POOLINGS:
            raise ValueError(
                f"pooling must be one of {POOLINGS}, got {pooling!r} for {arm!r}"
            )
        if arm in out and out[arm] != pooling:
            raise ValueError(f"--pooling sets {arm!r} twice, to different values")
        out[arm] = pooling
    return out


def build_bank_for_seed(kind, settings, args, examples):
    """One feature bank covering the seed's examples and the 36 test questions.

    This is the point of ``encode_all_layers``. The bank holds
    ``(n_layers+1, n_questions, dim)`` from a single forward pass, so sweeping
    every layer costs no extra passes and the head just slices a different row.
    Building a fresh extractor per layer, as an earlier version of this script
    did, means 29 extractions where one would do.

    Held in memory rather than written through ``FeatureCache``, because the
    question list changes with the seed (``generate`` re-fills the templates), so
    a disk cache would be written once and read never while costing about 2.8 GB
    for a 29-layer decoder sweep across 25 seeds.
    """
    from chartgen.router.cache import build_bank

    extractor = _extractor_for(kind, settings, args)
    questions = [e.question for e in examples] + [q.question for q in ACTIVE]
    # Order matters only in that every question the arm will be asked about must
    # be present; FeatureBank.subset raises on a miss rather than zero-filling.
    return build_bank(extractor, questions, cache=None, show_progress=False)


def build_finetune_arm(settings: Settings, args: argparse.Namespace, layer=None):
    """A fine-tuned decoder arm.

    ``layer`` maps onto ``n_layers``, which truncates the backbone. That makes
    ``--layers`` mean the same thing for this arm as for the frozen ones -- how
    deep a stack is being read -- and it is the experiment findings/008 points
    at: the frozen optimum is mid-stack, and whether that survives letting the
    backbone adapt is unknown.
    """
    from chartgen.router.finetune import FinetuneConfig, FinetunedArm

    n_layers = None
    if layer is not None and layer != "mean":
        n_layers = int(layer)
    config = FinetuneConfig(
        model_name=args.ft_model or settings.router_decoder,
        mode=args.ft_mode,
        lora_r=args.ft_rank,
        lora_alpha=args.ft_alpha if args.ft_alpha else args.ft_rank * 2,
        lr=args.ft_lr,
        epochs=args.ft_epochs,
        batch_size=args.batch_size,
        n_layers=n_layers,
        seed=0,
    )
    return FinetunedArm(config=config, strict_gate=not args.ft_allow_nonconvergence)


def build_arm(kind: str, settings: Settings, args: argparse.Namespace,
              bank=None, layer=None):
    """An arm that can score arbitrary questions.

    Pass ``bank`` to reuse cached features across layers. Without one the arm
    holds an extractor and recomputes, which is correct but wasteful for a
    sweep.
    """
    from chartgen.router.arms import FeatureHeadArm, FeatureHeadConfig, TfidfArm, TfidfConfig

    if kind == "tfidf":
        return TfidfArm(TfidfConfig())

    if kind == "finetune":
        return build_finetune_arm(settings, args, layer=layer)

    if layer is None:
        # Per-arm first, then a bare --layer, then the arm's own sane default.
        # -1 for the encoder because that is where a sentence encoder's signal
        # lives; a decoder given -1 is read at its next-token layer, which is
        # the findings/008 mistake.
        per, default = getattr(args, "layer_map", ({}, None))
        if kind in per:
            layer = per[kind]
        elif default is not None:
            layer = default
        else:
            layer = -1

    # The pooling belongs in the label whenever it was chosen explicitly.
    # Without it, a run at mean pooling and a run at last pooling both read
    # "decoder[L24]", so two reports that differ by 3 accuracy points look like
    # the same configuration measured twice, and --summarize cannot tell them
    # apart. Omitted when it is the arm's default, so existing labels and the
    # findings docs that quote them stay comparable.
    cond = getattr(args, "train_on", "template")
    suffix = "" if cond == "template" else f"|train={cond}"
    # The model goes in the label too. A scale sweep writes one report per
    # size, and without this every one of them would read "decoder[L14/mean]",
    # so --summarize could not tell 0.5B from 3B.
    chosen_model = getattr(args, "model", "") or ""
    if chosen_model:
        suffix = f"|{chosen_model.split('/')[-1]}{suffix}"
    label = f"{kind}[L{layer}]{suffix}"
    chosen_pooling = getattr(args, "pooling_map", {}).get(kind)
    if chosen_pooling:
        label = f"{kind}[L{layer}/{chosen_pooling}]{suffix}"

    if bank is not None:
        return FeatureHeadArm(
            bank=bank,
            config=FeatureHeadConfig(layer=layer),
            label=label,
        )
    return FeatureHeadArm(
        extractor=_extractor_for(kind, settings, args),
        config=FeatureHeadConfig(layer=layer),
        label=label,
    )


# ---------------------------------------------------------------------------
# one seed
# ---------------------------------------------------------------------------
def run_seed(kind: str, seed: int, settings: Settings, args: argparse.Namespace,
             bank=None, layer=None, examples=None, split=None) -> dict:
    """Fit one arm on one seed and score the 36 hand-written questions.

    ``examples``/``split`` are accepted so a layer sweep generates the dataset
    once per seed instead of once per layer. ``generate`` is seeded, so
    regenerating would give the same data, but it would also mean the bank and
    the split were built from separate calls, and this way they provably are
    not.
    """
    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split

    if examples is None:
        examples = build_examples(args, seed)
    if split is None:
        split = make_split(examples, args.split, args.dev_fraction, seed)

    arm = build_arm(kind, settings, args, bank=bank, layer=layer)
    # A fine-tune has its own stochasticity (shuffling, dropout, init), so the
    # run seed has to reach it or every "seed" would train identically and the
    # reported spread would be the split's alone.
    if hasattr(arm, "config") and hasattr(arm.config, "seed"):
        from dataclasses import replace as _replace

        arm.config = _replace(arm.config, seed=seed)
    arm.fit(split.train, split.dev)

    questions = [q.question for q in ACTIVE]
    probs = np.asarray(arm.predict_proba(questions), dtype=float)
    predicted = [LABEL_NAMES[int(i)] for i in probs.argmax(axis=1)]
    confidence = probs.max(axis=1)

    per_question = []
    for q, pred, conf, row in zip(ACTIVE, predicted, confidence, probs):
        per_question.append({
            "question": q.question,
            "gold": q.label,
            "phrasing": q.phrasing,
            "origin": q.origin,
            "predicted": pred,
            "correct": pred == q.label,
            "confidence": float(conf),
            "probabilities": {n: float(p) for n, p in zip(LABEL_NAMES, row)},
            "would_clarify": float(conf) < settings.clarify_threshold,
        })

    def cell(rows: list[dict]) -> dict:
        if not rows:
            return {"n": 0}
        return {
            "n": len(rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "mean_confidence": sum(r["confidence"] for r in rows) / len(rows),
            "clarify_rate": sum(r["would_clarify"] for r in rows) / len(rows),
            "answered_correctly": sum(
                r["correct"] and not r["would_clarify"] for r in rows
            ) / len(rows),
        }

    cells = {
        f"{label}/{phrasing}": cell(
            [r for r in per_question if r["gold"] == label and r["phrasing"] == phrasing]
        )
        for label in LABELS
        for phrasing in PHRASINGS
    }
    by_phrasing = {
        phrasing: cell([r for r in per_question if r["phrasing"] == phrasing])
        for phrasing in PHRASINGS
    }
    by_label = {
        label: cell([r for r in per_question if r["gold"] == label])
        for label in LABELS
    }

    return {
        "arm": arm.name,
        "kind": kind,
        "layer": str(layer if layer is not None else args.layer),
        "seed": seed,
        "overall": cell(per_question),
        "by_phrasing": by_phrasing,
        "by_label": by_label,
        "cells": cells,
        "frame_minus_free": (
            by_phrasing["frame"]["accuracy"] - by_phrasing["free"]["accuracy"]
        ),
        "per_question": per_question,
        "n_train": len(split.train),
        "n_dev": len(split.dev),
    }


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def _mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return float(arr.mean()) if arr.size else 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _t_interval(values: list[float]) -> tuple[float, float, float]:
    """Mean and a 95% t-interval. t, not normal, because n is 5."""
    from chartgen.experiment.seeds import t_critical_95

    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, mean, mean
    sd = float(arr.std(ddof=1))
    half = t_critical_95(arr.size - 1) * sd / float(np.sqrt(arr.size))
    return mean, mean - half, mean + half


def summarize(runs: list[dict]) -> dict:
    gaps = [r["frame_minus_free"] for r in runs]
    mean, low, high = _t_interval(gaps)
    wins = sum(1 for g in gaps if g > 0)
    losses = sum(1 for g in gaps if g < 0)
    out = {
        "arm": runs[0]["arm"],
        "kind": runs[0]["kind"],
        "n_seeds": len(runs),
        "frame_minus_free": {
            "mean": mean, "ci_low": low, "ci_high": high,
            "seeds_positive": wins, "seeds_negative": losses,
            "seeds_tied": len(gaps) - wins - losses,
            "spans_zero": low <= 0.0 <= high,
        },
    }
    for group in ("by_phrasing", "by_label"):
        out[group] = {}
        for key in runs[0][group]:
            for metric in ("accuracy", "mean_confidence", "clarify_rate",
                           "answered_correctly"):
                m, sd = _mean_sd([r[group][key][metric] for r in runs])
                out[group].setdefault(key, {})[metric] = {"mean": m, "sd": sd}
    out["cells"] = {}
    for key in runs[0]["cells"]:
        m, sd = _mean_sd([r["cells"][key]["accuracy"] for r in runs])
        c, _ = _mean_sd([r["cells"][key]["mean_confidence"] for r in runs])
        out["cells"][key] = {"accuracy_mean": m, "accuracy_sd": sd,
                             "mean_confidence": c,
                             "n": runs[0]["cells"][key]["n"]}
    return out


def paired_gap_vs_control(arm_runs: list[dict], control_runs: list[dict]) -> dict:
    """Is the arm better than TF-IDF on the free questions, seed by seed?

    Paired on seed, because both arms trained on the same draw. Reported with
    both a t-interval and an exact sign test, with ties excluded from the sign
    test rather than charged as losses.
    """
    from math import comb

    by_seed = {r["seed"]: r for r in control_runs}
    diffs: list[float] = []
    for run in arm_runs:
        control = by_seed.get(run["seed"])
        if control is None:
            continue
        diffs.append(
            run["by_phrasing"]["free"]["accuracy"]
            - control["by_phrasing"]["free"]["accuracy"]
        )
    if not diffs:
        return {"n_pairs": 0}

    mean, low, high = _t_interval(diffs)
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = len(diffs) - wins - losses
    decided = wins + losses
    if decided:
        k = min(wins, losses)
        tail = sum(comb(decided, i) for i in range(0, k + 1)) / (2 ** decided)
        p_sign = min(1.0, 2.0 * tail)
    else:
        p_sign = 1.0
    # The smallest two-sided p a sign test can return is 2/2**decided, so at
    # five decided seeds the floor is 0.0625 and the test cannot reach 0.05
    # however lopsided the result. Reported so the number is not misread as
    # weak evidence when it is actually the ceiling of the instrument.
    p_floor = (2.0 / (2 ** decided)) if decided else 1.0
    return {
        "n_pairs": len(diffs),
        "mean": mean, "ci_low": low, "ci_high": high,
        "wins": wins, "losses": losses, "ties": ties,
        "p_sign": p_sign,
        "p_sign_floor": min(1.0, p_floor),
        "sign_test_underpowered": p_floor > 0.05,
        "spans_zero": low <= 0.0 <= high,
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def print_report(summaries: dict[str, dict], all_runs: dict[str, list[dict]],
                 settings: Settings) -> None:
    print("\n" + "=" * 78)
    print("ROUTING HAND-WRITTEN QUESTIONS: does the frame carry the label?")
    print("=" * 78)

    design = design_summary()
    print(f"\n{design['n']} questions, {design['cells'].get('numeric/frame')} per cell, "
          f"{design.get('n_shared_openings')} shared openings")
    print(f"balanced={design['balanced']}  "
          f"openings balanced across labels={design['openings_label_balanced']}  "
          f"frame templates={design.get('frame_templates_used')}")
    print(f"clarify_threshold={settings.clarify_threshold}")

    print("\n--- accuracy by phrasing (mean over seeds, sd in brackets) " + "-" * 18)
    print(f"  {'arm':<18} {'frame':>16} {'free':>16} {'gap':>18}")
    for kind, s in summaries.items():
        fr = s["by_phrasing"]["frame"]["accuracy"]
        fe = s["by_phrasing"]["free"]["accuracy"]
        g = s["frame_minus_free"]
        flag = "" if not g["spans_zero"] else "  (spans 0)"
        print(f"  {s['arm']:<18} "
              f"{fr['mean']:.4f} [{fr['sd']:.3f}] "
              f"{fe['mean']:.4f} [{fe['sd']:.3f}] "
              f"{g['mean']:+.4f}{flag}")
        print(f"  {'':<18} {'':>16} {'':>16} "
              f"95% CI [{g['ci_low']:+.4f}, {g['ci_high']:+.4f}]  "
              f"{g['seeds_positive']}/{s['n_seeds']} seeds positive")

    print("\n--- what the system would actually do " + "-" * 39)
    print(f"  {'arm':<18} {'phrasing':<8} {'accuracy':>10} {'confidence':>12}"
          f" {'clarifies':>11} {'answers right':>14}")
    for kind, s in summaries.items():
        for phrasing in PHRASINGS:
            cell = s["by_phrasing"][phrasing]
            print(f"  {s['arm']:<18} {phrasing:<8} "
                  f"{cell['accuracy']['mean']:>10.4f} "
                  f"{cell['mean_confidence']['mean']:>12.4f} "
                  f"{cell['clarify_rate']['mean']:>11.4f} "
                  f"{cell['answered_correctly']['mean']:>14.4f}")

    print("\n--- per cell accuracy (label / phrasing) " + "-" * 36)
    # "frame" and "free" both abbreviate to "fr", so spell them out rather than
    # printing six columns with three repeated headings.
    short = {"frame": "frm", "free": "FREE"}
    header = "  " + f"{'arm':<18}" + "".join(
        f"{f'{l[:3]}/{short[p]}':>11}" for l in LABELS for p in PHRASINGS
    )
    print(header)
    for kind, s in summaries.items():
        row = "  " + f"{s['arm']:<18}"
        for label in LABELS:
            for phrasing in PHRASINGS:
                row += f"{s['cells'][f'{label}/{phrasing}']['accuracy_mean']:>11.3f}"
        print(row)

    if "tfidf" in all_runs and len(all_runs) > 1:
        print("\n--- each arm against the TF-IDF control, on the FREE questions "
              + "-" * 14)
        print("  (paired on seed. 'separated' needs BOTH the interval to clear "
              "zero AND the")
        print("   sign test below 0.05. 'disputed' means they disagree: take "
              "the weaker reading.)")
        for kind, runs in all_runs.items():
            if kind == "tfidf":
                continue
            cmp = paired_gap_vs_control(runs, all_runs["tfidf"])
            if not cmp.get("n_pairs"):
                continue
            # BOTH tests must agree. This used to read the t-interval alone,
            # which printed "separated" for the 2026-11-26 LoRA dev winner at
            # +0.0210 [+0.0042, +0.0379] with a sign test of p=0.1797 on
            # 54W-40L. A t-interval that barely clears zero and a sign test at
            # p=0.18 are not the same claim, and the label was about to be
            # quoted in a presentation as though they were.
            #
            # The project's own rule, written when the two first disagreed, is
            # to take the weaker reading. So disagreement gets its own verdict
            # rather than being resolved in favour of the more flattering test.
            SIGN_ALPHA = 0.05
            if cmp["spans_zero"]:
                verdict = "indistinguishable"
            elif cmp["p_sign"] >= SIGN_ALPHA:
                verdict = "disputed"
            else:
                verdict = "separated"
            cmp["verdict"] = verdict
            note = ""
            if verdict == "disputed":
                note = ("  [interval clears zero, sign test does not; "
                        "treat as not demonstrated]")
            if cmp.get("sign_test_underpowered"):
                note = (f"  [sign test cannot go below "
                        f"{cmp['p_sign_floor']:.4f} at this n]")
            print(f"  {summaries[kind]['arm']:<18} "
                  f"{cmp['mean']:+.4f} [{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}]  "
                  f"{cmp['wins']}W-{cmp['losses']}L-{cmp['ties']}T  "
                  f"p_sign={cmp['p_sign']:.4f}  {verdict}{note}")

    print("\n--- questions every arm got wrong, every seed " + "-" * 31)
    consistent: dict[str, dict] = {}
    for kind, runs in all_runs.items():
        for run in runs:
            for row in run["per_question"]:
                key = row["question"]
                entry = consistent.setdefault(
                    key, {"wrong": 0, "total": 0, "gold": row["gold"],
                          "phrasing": row["phrasing"], "preds": set()}
                )
                entry["total"] += 1
                if not row["correct"]:
                    entry["wrong"] += 1
                    entry["preds"].add(row["predicted"])
    always_wrong = [(q, e) for q, e in consistent.items()
                    if e["wrong"] == e["total"] and e["total"]]
    if not always_wrong:
        print("  none")
    for question, entry in sorted(always_wrong, key=lambda kv: kv[1]["phrasing"]):
        print(f"  [{entry['phrasing']:5}] gold={entry['gold']:<8} "
              f"predicted={sorted(entry['preds'])}")
        print(f"          {question}")


# ---------------------------------------------------------------------------
# layer sweep
# ---------------------------------------------------------------------------
def resolve_layers(raw: str, n_entries: int) -> list:
    """``all`` -> every hidden-states entry; otherwise a comma list, or 'mean'.

    ``n_entries`` is ``n_layers + 1``: index 0 is the embedding output, not a
    transformer layer, and it is included because a readout that works there
    would itself be worth knowing.
    """
    raw = raw.strip()
    if raw == "all":
        return list(range(n_entries))
    out = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        out.append("mean" if token == "mean" else int(token))
    return out


def sweep_layers(kind: str, settings: Settings, args: argparse.Namespace,
                 layers_spec: str) -> dict[str, list[dict]]:
    """Every layer, every seed, one forward pass per seed.

    Returns runs keyed by ``"<kind>@L<layer>"`` so the existing aggregation and
    paired-comparison code works unchanged.
    """
    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split

    out: dict[str, list[dict]] = {}
    layers: list | None = None

    # The fine-tuned arm has no frozen features to cache, so every (layer, seed)
    # pair is a separate training run. Sweeping layers is therefore N times the
    # cost here, where for the frozen arms it is free.
    needs_bank = kind != "finetune"

    for seed in range(args.seeds):
        examples = build_examples(args, seed)
        split = make_split(examples, args.split, args.dev_fraction, seed)
        bank = build_bank_for_seed(kind, settings, args, examples) if needs_bank else None
        if layers is None:
            if needs_bank:
                layers = resolve_layers(layers_spec, bank.n_entries)
            else:
                if layers_spec.strip() == "all":
                    raise SystemExit(
                        "--layers all is refused for the finetune arm: every layer "
                        "is a separate training run, so 'all' would be 29x the "
                        "cost. Name the layers explicitly, e.g. --layers 11,15,19."
                    )
                layers = resolve_layers(layers_spec, 10_000)
            if needs_bank:
                print(f"  {bank.n_entries} hidden-states entries, "
                      f"sweeping {len(layers)} of them", flush=True)
            else:
                print(f"  sweeping {len(layers)} backbone depth(s): {layers}; "
                      f"each is a separate training run", flush=True)
        for layer in layers:
            run = run_seed(kind, seed, settings, args, bank=bank, layer=layer,
                           examples=examples, split=split)
            out.setdefault(f"{kind}@L{layer}", []).append(run)
        done = out[f"{kind}@L{layers[0]}"]
        print(f"  seed {seed}: {len(layers)} layers fitted "
              f"(L{layers[0]} free={done[-1]['by_phrasing']['free']['accuracy']:.4f})",
              flush=True)
        del bank
    return out


def print_layer_report(kind: str, summaries: dict[str, dict],
                       all_runs: dict[str, list[dict]], settings: Settings,
                       control_runs: list[dict] | None) -> None:
    """Layer by cell, which is the only shape that answers the question.

    An overall accuracy column per layer would hide the thing being looked for:
    findings/007 found the decoder strong on textual and at chance on numeric at
    layer -1, so what matters is whether any single layer is good at both, not
    whether some layer has a good average.
    """
    keys = [k for k in summaries if k.startswith(f"{kind}@L")]

    def sort_key(k: str):
        tag = k.split("@L", 1)[1]
        return (1, 0) if tag == "mean" else (0, int(tag))

    keys.sort(key=sort_key)

    print("\n" + "=" * 86)
    print(f"LAYER SWEEP: {kind}, free-phrased accuracy per route class")
    print("=" * 86)
    print("  (the question is whether one layer is good at ALL THREE, "
          "not whether one has a good mean)")
    print()
    header = (f"  {'layer':>6} {'num/FREE':>10} {'tex/FREE':>10} {'hyb/FREE':>10}"
              f" {'free all':>10} {'frame all':>10} {'gap':>9} {'vs tfidf':>10}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    best = None
    for key in keys:
        summary = summaries[key]
        cells = summary["cells"]
        free = summary["by_phrasing"]["free"]["accuracy"]["mean"]
        frame = summary["by_phrasing"]["frame"]["accuracy"]["mean"]
        gap = summary["frame_minus_free"]["mean"]
        vs = ""
        if control_runs:
            cmp = paired_gap_vs_control(all_runs[key], control_runs)
            if cmp.get("n_pairs"):
                star = "" if cmp["spans_zero"] else "*"
                vs = f"{cmp['mean']:+.4f}{star}"
        # Worst cell is the figure to optimise: an arm is only usable if it has
        # no hole, which is findings/007's whole point.
        worst = min(cells[f"{lab}/free"]["accuracy_mean"] for lab in LABELS)
        if best is None or worst > best[0]:
            best = (worst, key)
        print(f"  {key.split('@L')[1]:>6} "
              f"{cells['numeric/free']['accuracy_mean']:>10.3f} "
              f"{cells['textual/free']['accuracy_mean']:>10.3f} "
              f"{cells['hybrid/free']['accuracy_mean']:>10.3f} "
              f"{free:>10.4f} {frame:>10.4f} {gap:>+9.4f} {vs:>10}")
    print("  " + "-" * (len(header) - 2))
    print("  * = the paired interval against the TF-IDF control excludes zero")
    if best:
        print(f"\n  best worst-cell: layer {best[1].split('@L')[1]} "
              f"at {best[0]:.3f}")
        print("  Read that as the layer with no hole, which is not necessarily")
        print("  the layer with the best average.")


def paired_from_reports(path: Path) -> int:
    """Recompute paired comparisons from saved reports.

    WHY THIS EXISTS. Every invocation of a break-run stage wrote to
    ``stageN.log``, so three conditions sharing stage 5 overwrote one another
    and the last one failed, leaving its traceback where the paired comparison
    for the best result in the project used to be. The number itself was never
    lost: every report carries the per-seed records, which is all the paired
    test needs. So this reads them back rather than spending GPU hours
    reproducing a measurement already made.

    It also means a paired comparison can be recomputed whenever the verdict
    rule changes, without rerunning anything, which matters because that rule
    changed on 2026-11-27 to require the sign test to agree.
    """
    reports = ([path] if path.is_file()
               else sorted(path.glob("*.json")) if path.is_dir() else [])
    if not reports:
        print(f"no reports at {path}", file=sys.stderr)
        return 2

    print(f"\nrecomputed from {len(reports)} report(s)")
    print("  'separated' needs BOTH the interval to clear zero AND the sign "
          "test below 0.05.")
    print("  'disputed' means they disagree: take the weaker reading.\n")
    hdr = (f"  {'report':<24}{'arm':<34}{'gap':>9}  {'95% CI':<22}"
           f"{'W-L-T':>12}{'p_sign':>9}  verdict")
    print(hdr)
    print("  " + "-" * (len(hdr) + 6))

    any_rows = False
    for r in reports:
        try:
            d = json.loads(r.read_text())
        except (OSError, ValueError) as exc:
            print(f"  {r.name}: unreadable ({exc})")
            continue
        runs = d.get("runs") or {}
        control = runs.get("tfidf")
        if not control:
            print(f"  {r.name}: no tfidf control recorded, cannot pair")
            continue
        split = d.get("handwritten_split", "?")
        for kind, arm_runs in sorted(runs.items()):
            if kind == "tfidf" or not arm_runs:
                continue
            cmp = paired_gap_vs_control(arm_runs, control)
            if not cmp.get("n_pairs"):
                continue
            if cmp["spans_zero"]:
                verdict = "indistinguishable"
            elif cmp["p_sign"] >= 0.05:
                verdict = "disputed"
            else:
                verdict = "separated"
            label = d.get("summaries", {}).get(kind, {}).get("arm", kind)
            ci = f"[{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}]"
            print(f"  {r.name[:23]:<24}{str(label)[:33]:<34}"
                  f"{cmp['mean']:+9.4f}  {ci:<22}"
                  f"{cmp['wins']}W-{cmp['losses']}L-{cmp['ties']}T".ljust(12)
                  + f"{cmp['p_sign']:>9.4f}  {verdict}  [{split}]")
            any_rows = True
    if not any_rows:
        print("  nothing comparable found")
        return 3
    print()
    return 0


def summarize_dir(path: Path) -> int:
    """Tabulate every report JSON in a directory, one row per arm per file.

    For reading an overnight grid in the morning. Deliberately does no
    statistics across files: each report was produced by its own process with
    its own seeds, so a paired comparison between two of them would need the
    per-seed records lined up by seed, which is a different and more careful job
    than printing a table. This prints what each config got and leaves the
    comparison to a run that measures the configs together.
    """
    if not path.is_dir():
        print(f"not a directory: {path}")
        return 2
    reports = sorted(path.glob("*.json"))
    if not reports:
        print(f"no report JSONs in {path}")
        return 2

    print(f"\n{len(reports)} report(s) in {path}\n")
    header = (f"  {'file':<22}{'arm':<26}{'frame':>8}{'free':>8}{'gap':>9}"
              f"{'seeds':>7}{'tex/free':>10}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    rows = []
    for r in reports:
        try:
            d = json.loads(r.read_text())
        except (OSError, ValueError) as exc:
            print(f"  {r.name:<22}unreadable: {exc}")
            continue
        for arm_key, s_ in sorted(d.get("summaries", {}).items()):
            byph = s_.get("by_phrasing", {})
            g = s_.get("frame_minus_free", {})
            frame = byph.get("frame", {}).get("accuracy", {}).get("mean")
            free = byph.get("free", {}).get("accuracy", {}).get("mean")
            tex = s_.get("cells", {}).get("textual/free", {}).get("accuracy_mean")
            gap = g.get("mean")
            n = s_.get("n_seeds")
            rows.append((r.name, s_.get("arm", arm_key), frame, free, gap, n,
                         tex, d.get("handwritten_split")))

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) else "-"

    for name, arm, frame, free, gap, n, tex, _split in rows:
        print(f"  {name[:21]:<22}{str(arm)[:25]:<26}{fmt(frame):>8}{fmt(free):>8}"
              f"{fmt(gap):>9}{str(n):>7}{fmt(tex):>10}")

    best = [r for r in rows if isinstance(r[3], (int, float))]
    if best:
        top = max(best, key=lambda r: r[3])
        print(f"\n  best free accuracy: {top[3]:.4f}  ({top[1]} in {top[0]})")
        # Whether this is a maximum-over-configs depends on how the reports got
        # here, and saying so unconditionally was wrong. A directory of TEST
        # reports whose configuration was chosen on DEV holds held-out numbers,
        # and calling those optimistic invites a caveat that does not apply.
        splits = {r[7] for r in rows if len(r) > 7}
        if splits == {"test"}:
            print("  every report here is scored on the held-out TEST half, so "
                  "this is NOT a")
            print("  maximum over configurations. It is a held-out estimate, "
                  "provided the")
            print("  configuration was chosen on DEV.")
        else:
            print("  reports here are not all on the TEST half, so this may be "
                  "a maximum over")
            print("  configurations and therefore optimistic. Check "
                  "handwritten_split per report.")
    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="tfidf,hashed",
                    help="comma separated: tfidf,hashed,encoder,decoder,finetune")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--split", default="template_disjoint",
                    choices=["template_disjoint", "template_disjoint_balanced", "random"])
    ap.add_argument("--dev-fraction", type=float, default=0.25)
    ap.add_argument("--layer", default="-1",
                    help="layer to read. A bare value applies to every feature "
                         "arm; 'decoder=26' sets only the decoder and leaves "
                         "the encoder at -1, which is correct for it. Mixing a "
                         "decoder layer into the encoder raises IndexError, "
                         "because bge has 12 layers and Qwen2.5-1.5B has 28.")
    ap.add_argument("--layers", default="",
                    help="sweep layers instead of using --layer: 'all', or a "
                         "comma list like '0,8,16,24,28', or 'mean'. One forward "
                         "pass per seed covers every layer.")
    ap.add_argument("--model", default="",
                    help="override the feature arm's checkpoint, e.g. "
                         "Qwen/Qwen2.5-3B. Empty uses settings.router_decoder "
                         "for the decoder and settings.router_encoder for the "
                         "encoder. Needed for a model-scale sweep.")
    ap.add_argument("--pooling", default="",
                    help="per-arm pooling override as arm=value pairs, e.g. "
                         "'decoder=mean'. Empty means ARM_DEFAULT_POOLING, "
                         "which sends the decoder to 'last'. A pre-committed "
                         "configuration from depth_decoder is a layer AND a "
                         "pooling, so pass both. A bare value is rejected: it "
                         "would force the encoder off its trained cls pooling.")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ft-model", default="",
                    help="finetune arm: model name (default settings.router_decoder)")
    ap.add_argument("--ft-mode", default="lora", choices=["lora", "full", "head_only"])
    ap.add_argument("--ft-rank", type=int, default=16)
    ap.add_argument("--ft-alpha", type=int, default=0,
                    help="0 means 2x rank, which keeps alpha/r fixed as rank varies")
    ap.add_argument("--ft-lr", type=float, default=2e-4)
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--ft-allow-nonconvergence", action="store_true",
                    help="record runs that fail the convergence gate instead of "
                         "raising; for deliberately exploring bad configs")
    ap.add_argument("--gpu", default=None,
                    help="CUDA device index; applied before torch is imported")
    ap.add_argument("--out", default="")
    ap.add_argument("--train-on", default="template",
                    choices=["template", "both", "natural"],
                    help="what the router trains on. 'both' and 'natural' need "
                         "--natural-corpus. All three are scored on the same "
                         "held-out hand-written questions.")
    ap.add_argument("--natural-corpus", default="",
                    help="JSONL corpus from scripts/make_natural.py")
    ap.add_argument("--handwritten-split", default="test",
                    choices=["dev", "test", "all"],
                    help="which half of the hand-written set to score. Choose "
                         "configurations on 'dev' and report 'test'. Defaults "
                         "to 'test' so an unthinking invocation reports the "
                         "held-out half rather than the one used for selection. "
                         "'all' is for describing the set, not for choosing a "
                         "configuration and then reporting it.")
    ap.add_argument("--paired", default="",
                    help="recompute the paired comparison against the TF-IDF "
                         "control from saved reports, for a file or a "
                         "directory. The per-seed records are in every report, "
                         "so this needs no GPU and no rerun.")
    ap.add_argument("--summarize", default="",
                    help="tabulate a directory of report JSONs written by earlier "
                         "runs and exit; for reading an overnight grid in the "
                         "morning without rerunning anything")
    args = ap.parse_args(argv)

    if args.summarize:
        return summarize_dir(Path(args.summarize))

    if args.paired:
        return paired_from_reports(Path(args.paired))

    try:
        args.layer_map = parse_layer_map(args.layer)
    except ValueError as exc:
        print(f"bad --layer: {exc}")
        return 2
    unknown_layer_arms = set(args.layer_map[0]) - {
        "tfidf", "hashed", "encoder", "decoder", "finetune"}
    if unknown_layer_arms:
        print(f"--layer names unknown arm(s): {sorted(unknown_layer_arms)}")
        return 2

    try:
        args.pooling_map = parse_pooling(args.pooling)
    except ValueError as exc:
        print(f"bad --pooling: {exc}")
        return 2
    unknown_arms = set(args.pooling_map) - {
        "tfidf", "hashed", "encoder", "decoder", "finetune"}
    if unknown_arms:
        print(f"--pooling names unknown arm(s): {sorted(unknown_arms)}")
        return 2

    kinds = [k.strip() for k in args.arms.split(",") if k.strip()]
    unknown = set(kinds) - {"tfidf", "hashed", "encoder", "decoder", "finetune"}
    if unknown:
        print(f"unknown arm(s): {sorted(unknown)}")
        return 2
    # The control first, and always, because it decides whether anything else
    # measured here means anything.
    if "tfidf" not in kinds:
        kinds.insert(0, "tfidf")
        print("note: added the tfidf control; it is what the other arms are read against")
    kinds = ["tfidf"] + [k for k in kinds if k != "tfidf"]

    settings = Settings.load()
    design = design_summary()
    # Every check the design depends on, not just the two it started with. The
    # failure mode of hand-editing six parallel lists is an opening that appears
    # twice for one label and not at all for another, which silently
    # reintroduces the leak the design exists to remove.
    broken = [
        name for name, ok in (
            ("balanced cells", design["balanced"]),
            ("openings balanced across labels", design["openings_label_balanced"]),
            ("declared openings match those used",
             design.get("openings_declared_match_used", True)),
            ("no duplicate questions", not design.get("duplicate_questions")),
            ("no stale DISPUTABLE entries", not design.get("stale_disputable")),
            ("no company confined to one label",
             not design.get("companies_under_one_label")),
        ) if not ok
    ]
    if broken:
        print(f"REFUSING TO RUN: the question design fails {broken}")
        print(json.dumps(design, indent=2))
        return 1

    if args.train_on != "template":
        if not args.natural_corpus:
            print(f"--train-on {args.train_on} requires --natural-corpus")
            return 2
        if not Path(args.natural_corpus).is_file():
            print(f"no such natural corpus: {args.natural_corpus}")
            return 2
        # Read it once up front so a missing or malformed corpus fails in the
        # first second rather than after the models have loaded.
        try:
            from chartgen.router.paraphrase import read_corpus

            n_nat = len(read_corpus(args.natural_corpus))
        except (OSError, ValueError) as exc:
            print(f"cannot read {args.natural_corpus}: {exc}")
            return 2
        print(f"natural corpus: {n_nat} questions from {args.natural_corpus}")

    active = set_active(args.handwritten_split)
    sp = split_summary()
    if sp["straddling_openings"]:
        print(f"REFUSING TO RUN: openings straddle the dev/test split: "
              f"{sp['straddling_openings']}")
        return 1
    print(f"\nscoring the {args.handwritten_split.upper()} half: "
          f"{len(active)} of {len(QUESTIONS)} questions")
    if args.handwritten_split == "all":
        print("  NOTE: 'all' includes the half used for configuration choice, "
              "so a number from it is not a held-out estimate")

    started = time.time()
    all_runs: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}
    swept: list[str] = []

    for kind in kinds:
        if args.layers and kind != "tfidf":
            print(f"\n[{kind}] layer sweep, {args.seeds} seeds ...", flush=True)
            swept.append(kind)
            runs_by_key = sweep_layers(kind, settings, args, args.layers)
            for key, runs in runs_by_key.items():
                all_runs[key] = runs
                summaries[key] = summarize(runs)
            continue
        print(f"\n[{kind}] {args.seeds} seeds ...", flush=True)
        runs = []
        for seed in range(args.seeds):
            run = run_seed(kind, seed, settings, args)
            runs.append(run)
            print(f"  seed {seed}: frame={run['by_phrasing']['frame']['accuracy']:.4f} "
                  f"free={run['by_phrasing']['free']['accuracy']:.4f} "
                  f"gap={run['frame_minus_free']:+.4f}", flush=True)
        all_runs[kind] = runs
        summaries[kind] = summarize(runs)

    if swept:
        for kind in swept:
            print_layer_report(kind, summaries, all_runs, settings,
                               all_runs.get("tfidf"))
        # The per-arm table would print 30 near-identical rows in a sweep, so
        # only the control and the sweep's own report are shown.
        control_only = {k: v for k, v in summaries.items() if k == "tfidf"}
        if control_only:
            print_report(control_only, {"tfidf": all_runs["tfidf"]}, settings)
    else:
        print_report(summaries, all_runs, settings)

    out_path = Path(args.out) if args.out else (
        REPO / "artifacts" / "handwritten" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from chartgen.router.datagen import corpus_fingerprint

    out_path.write_text(json.dumps({
        "args": vars(args),
        "corpus": corpus_fingerprint(),
        "clarify_threshold": settings.clarify_threshold,
        "design": design,
        "handwritten_split": args.handwritten_split,
        "train_on": args.train_on,
        "natural_corpus": args.natural_corpus,
        "n_scored": len(active),
        "split_summary": sp,
        "summaries": summaries,
        "runs": all_runs,
        "elapsed_seconds": round(time.time() - started, 1),
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nreport  {out_path}")
    print(f"elapsed {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

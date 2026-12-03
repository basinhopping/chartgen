#!/usr/bin/env python3
"""Train one router adapter and keep it, for the live demo.

Why this script exists
----------------------
Every number in the record comes from ``handwritten_probe.py``, which trains an
arm, scores it, and discards the weights. The reported LoRA figure is a mean
over a hundred such throwaway fits. That is the right way to report a result and
it leaves nothing to demo with: the pipeline in ``cli.py`` falls back to the
TF-IDF control, which is the weakest arm in the record on naturally phrased
questions (0.6942 free accuracy against 0.8392, and 0.6042 on textual
questions, where a live demo is most likely to land).

So this trains the reported configuration once, saves it, and reports what that
single fit scores. It is deliberately NOT a new experiment:

  * The configuration is passed in, not searched. Searching hyperparameters
    here and reporting from here would repeat the mistake findings/009 is
    about.
  * The training data is built exactly as the probe builds it for
    ``--train-on template``: ``generate(n_per_class=..., seed=...)`` then
    ``make_split(..., "template_disjoint", 0.25, seed)``.

Choosing WHICH fit to ship
--------------------------
One fit is not the reported figure. With ``--seeds N`` this trains N adapters
at the same configuration and keeps one. That selection is made on the
hand-written DEV half and nothing else, which is the project's standing rule:
configuration choices come from dev, reported numbers come from test. Which of
several equivalent fits goes into the demo is a configuration choice.

The reason this is not optional. On the node, 100 seeds of this exact
configuration put the textual/free cell between 0.7500 and 1.0000. A fit
trained on different hardware landed at 0.5833, below all hundred, because
training loss reaches exactly 0.0 and a perfectly fitted adapter's boundary on
naturally phrased questions is only weakly determined. Shipping an arbitrary
fit therefore risks a demo materially worse than the measurement it stands for,
and picking by eye on the test half would be dishonest. Dev selection is the
way out that costs nothing but GPU minutes.

The test numbers printed for the winner are its own, measured once. They are
not the reported figure, which is a mean over 100 fits, and the output says so.

Two numbers per cell
--------------------
``accuracy`` is the argmax being right. ``answered_correctly`` also requires
the confidence to clear ``settings.clarify_threshold``, below which the live
pipeline asks for clarification instead of answering. The demo runs the second
behaviour, so both are reported; quoting only the first overstates what a
person at the keyboard will see.

Usage, on a machine with the GPU and the weights:

    python scripts/train_demo_router.py \
        --out artifacts/demo_router --rank 64 --lr 2e-4 --epochs 3 \
        --per-class 200 --batch-size 16 --seeds 5

Add ``--n-layers N`` only if the reported run truncated the backbone. The
reported rank-64 run did not, so leave it off.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from chartgen.config import Settings  # noqa: E402
from chartgen.router.handwritten import questions as hw_questions  # noqa: E402
from chartgen.router.labels import LABEL_NAMES  # noqa: E402

LABELS = ("numeric", "textual", "hybrid")
PHRASINGS = ("frame", "free")

#: The reported figures for this configuration, so the output can put the
#: measurement beside the claim instead of leaving the reader to look it up.
#: Source: artifacts/handwritten/break/lora-template.json, 100 seeds, test half.
REPORTED = {
    "free": 0.8392, "frame": 0.9657, "gap": 0.1265,
    "textual/free": 0.9592,
    "textual/free_min": 0.7500, "textual/free_max": 1.0000,
    "free_min": 0.6667, "free_max": 1.0000,
}


def score(arm, items, threshold: float) -> dict:
    """Both accuracies over a set of hand-written questions.

    ``accuracy`` is the argmax being right. ``answered_correctly`` also needs
    the confidence to clear the clarification threshold, which is what the live
    pipeline requires before it answers at all. The probe reports both and the
    two differ by several points, so reporting one of them silently would make
    these numbers incomparable with the table they are meant to sit beside.
    """
    if not items:
        return {"n": 0, "accuracy": float("nan"),
                "answered_correctly": float("nan"), "clarify_rate": float("nan"),
                "rows": []}
    probs = np.asarray(arm.predict_proba([q.question for q in items]), dtype=float)
    predicted = [LABEL_NAMES[int(i)] for i in probs.argmax(axis=1)]
    confidence = probs.max(axis=1)
    rows, correct, answered, clarified = [], 0, 0, 0
    for q, pred, conf in zip(items, predicted, confidence):
        hit = pred == q.label
        clarify = float(conf) < threshold
        correct += int(hit)
        clarified += int(clarify)
        answered += int(hit and not clarify)
        rows.append({
            "question": q.question, "gold": q.label, "predicted": pred,
            "phrasing": q.phrasing, "correct": hit,
            "clarified": clarify, "confidence": round(float(conf), 4),
        })
    n = len(items)
    return {
        "n": n,
        "accuracy": correct / n,
        "answered_correctly": answered / n,
        "clarify_rate": clarified / n,
        "rows": rows,
    }


def breakdown(arm, split: str, threshold: float) -> dict:
    """Free, frame, the gap and the per-class cells, on one half of the set.

    Predictions are taken in ONE pass over the whole half and grouped
    afterwards, the way the probe does it, rather than one pass per cell.
    Scoring a 12-question cell on its own changes the padding in the batch, and
    while that should not change a prediction it is a difference with no
    upside, and it put a cell two questions away from the probe's own number.
    """
    items = hw_questions(split=split)
    whole = score(arm, items, threshold)
    by_question = {r["question"]: r for r in whole["rows"]}

    def regroup(subset):
        rows = [by_question[q.question] for q in subset]
        if not rows:
            return {"n": 0, "accuracy": float("nan"),
                    "answered_correctly": float("nan"),
                    "clarify_rate": float("nan")}
        n = len(rows)
        return {
            "n": n,
            "accuracy": sum(r["correct"] for r in rows) / n,
            "answered_correctly": sum(
                r["correct"] and not r["clarified"] for r in rows) / n,
            "clarify_rate": sum(r["clarified"] for r in rows) / n,
        }

    out: dict = {"split": split, "n": whole["n"], "cells": {},
                 "overall": {k: whole[k] for k in
                             ("accuracy", "answered_correctly", "clarify_rate")}}
    for phrasing in PHRASINGS:
        out[phrasing] = regroup(hw_questions(phrasing=phrasing, split=split))
    out["gap"] = out["frame"]["accuracy"] - out["free"]["accuracy"]
    for label in LABELS:
        for phrasing in PHRASINGS:
            out["cells"][f"{label}/{phrasing}"] = regroup(
                hw_questions(label=label, phrasing=phrasing, split=split))
    worst = min(out["cells"], key=lambda k: out["cells"][k]["accuracy"])
    out["worst_cell"] = worst
    out["worst_cell_value"] = out["cells"][worst]["accuracy"]
    out["per_question"] = whole["rows"]
    return out


def free_vs_frame_line(b: dict) -> str:
    return ("free %.4f  frame %.4f  gap %.4f  worst %s %.4f"
            % (b["free"]["accuracy"], b["frame"]["accuracy"], b["gap"],
               b["worst_cell"], b["worst_cell_value"]))




def build_config(args, seed: int, settings):
    from chartgen.router.finetune import FinetuneConfig

    return FinetuneConfig(
        model_name=args.model or settings.router_decoder,
        mode=args.mode,
        lora_r=args.rank,
        lora_alpha=args.alpha if args.alpha else args.rank * 2,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_layers=args.n_layers,
        seed=seed,
        keep_adapter=True,
    ).validate()


def free_gpu(arm) -> None:
    """Let go of one candidate's weights before fitting the next.

    Five 1.5B backbones do not fit on a 16 GB card, and without this the second
    fit dies with an out-of-memory error that looks like a configuration
    problem rather than a bookkeeping one.
    """
    try:
        trainer = getattr(arm, "trainer", None)
        if trainer is not None:
            trainer.model = None
            trainer.tokenizer = None
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def _finish_ensemble(args, good, out_dir, candidates_dir, reference,
                     threshold, results, started):
    """Keep every converged fit and average them, instead of picking one.

    The case for this over dev selection is in the module docstring: across
    five fits of identical settings, test free accuracy ranged 0.7222 to
    0.9167, and dev ranking did not predict test ranking because both halves
    are small enough that every difference sits inside the noise. Selecting on
    a noisy signal gets you an average fit, not a good one. Averaging the fits
    removes the variance instead of gambling on it.

    Before reporting anything, this checks that the members actually differ
    through the shared backbone. If PEFT ever stopped switching the classifier
    head along with the LoRA weights, every member would return the same vector
    and the ensemble would be one fit counted five times, which would look
    exactly like success.
    """
    from chartgen.router.saved import (
        ADAPTER_DIR, MANIFEST_NAME, RouterManifest, load_arm,
        verify_ensemble_members,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    members: list[str] = []
    for r in sorted(good, key=lambda r: r["seed"]):
        name = f"members/seed{r['seed']}"
        dest = out_dir / name
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(Path(r["dir"])), str(dest))
        members.append(name)
    shutil.rmtree(candidates_dir, ignore_errors=True)

    # A stale single-adapter directory alongside an ensemble manifest would be
    # ignored silently, so it goes.
    stale = out_dir / ADAPTER_DIR
    if stale.exists():
        shutil.rmtree(stale, ignore_errors=True)

    manifest = RouterManifest.from_config(
        reference,
        trained_on=f"template/{args.per_class}-per-class/"
                   f"seeds{args.first_seed}-{args.first_seed + args.seeds - 1}",
        n_train=good[0]["history"].get("n_train", 0),
        metrics={},
        note=f"demo router; {len(members)} fits averaged over one backbone",
    )
    manifest = replace(manifest, members=members)
    (out_dir / MANIFEST_NAME).write_text(manifest.to_json(), encoding="utf-8")

    print()
    print(f"  built an ensemble of {len(members)} fits")
    probe = [q.question for q in hw_questions(split="dev")][:12]
    check = verify_ensemble_members(manifest, out_dir, probe)
    print(f"  members differ: {check['distinct']} "
          f"(largest disagreement {check['max_disagreement']:.4f})")
    if not check["distinct"]:
        print("\n  MEMBERS ARE IDENTICAL. Adapter switching is not working, so",
              file=sys.stderr)
        print("  this would be one fit counted "
              f"{len(members)} times. Nothing is being reported.",
              file=sys.stderr)
        return 1

    arm = load_arm(out_dir)
    dev = breakdown(arm, "dev", threshold)
    test = breakdown(arm, "test", threshold)

    metrics = {
        "split": "test",
        "free": round(test["free"]["accuracy"], 4),
        "frame": round(test["frame"]["accuracy"], 4),
        "gap": round(test["gap"], 4),
        "free_answered": round(test["free"]["answered_correctly"], 4),
        "textual_free": round(test["cells"]["textual/free"]["accuracy"], 4),
        "worst_cell": test["worst_cell"],
        "worst_cell_value": round(test["worst_cell_value"], 4),
        "dev_free": round(dev["free"]["accuracy"], 4),
        "members": len(members),
    }
    manifest = replace(manifest, metrics=metrics)
    (out_dir / MANIFEST_NAME).write_text(manifest.to_json(), encoding="utf-8")

    print()
    print("  the ensemble, measured once on the held-out test half")
    print("  " + "-" * 72)
    print(f"  {'':<22}{'ensemble':>10}  {'best fit':>10}  {'worst fit':>10}  "
          f"{'reported':>10}")
    spread_free = [r["test"]["free"]["accuracy"] for r in good]
    spread_tf = [r["test"]["cells"]["textual/free"]["accuracy"] for r in good]
    rows = [
        ("free accuracy", test["free"]["accuracy"], max(spread_free),
         min(spread_free), REPORTED["free"]),
        ("frame accuracy", test["frame"]["accuracy"],
         max(r["test"]["frame"]["accuracy"] for r in good),
         min(r["test"]["frame"]["accuracy"] for r in good), REPORTED["frame"]),
        ("frame - free gap", test["gap"],
         min(r["test"]["gap"] for r in good),
         max(r["test"]["gap"] for r in good), REPORTED["gap"]),
        ("textual/free", test["cells"]["textual/free"]["accuracy"],
         max(spread_tf), min(spread_tf), REPORTED["textual/free"]),
    ]
    for name, ens, best, worst, ref in rows:
        print(f"  {name:<22}{ens:>10.4f}  {best:>10.4f}  {worst:>10.4f}  "
              f"{ref:>10.4f}")
    print()
    print("  'best fit' and 'worst fit' are the range across the members, to")
    print("  show what the averaging is removing. The ensemble number is one")
    print("  measurement of one object and is not comparable with the reported")
    print("  mean, which describes single fits.")
    print()
    print(f"  dev free {dev['free']['accuracy']:.4f}  "
          f"test free {test['free']['accuracy']:.4f}  "
          f"clarify rate {test['free']['clarify_rate']:.4f}")
    print()
    print(f"  saved     {out_dir}")
    print(f"  members   {', '.join(members)}")

    record = {
        "args": vars(args),
        "config": reference.tag(),
        "model_name": reference.model_name,
        "clarify_threshold": threshold,
        "mode": "ensemble",
        "members": members,
        "member_check": check,
        "ensemble_dev": {k: v for k, v in dev.items() if k != "per_question"},
        "ensemble_test": {k: v for k, v in test.items() if k != "per_question"},
        "reported_reference": REPORTED,
        "candidates": results,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out_dir / "training_record.json").write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"  record    {out_dir / 'training_record.json'}")
    print(f"  elapsed   {time.time() - started:.1f}s")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="artifacts/demo_router",
                    help="directory to write the adapter and manifest into")
    ap.add_argument("--model", default="",
                    help="backbone; defaults to settings.router_decoder")
    ap.add_argument("--mode", default="lora", choices=["lora", "full", "head_only"])
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=0,
                    help="0 means rank*2, which is what the probe does")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--per-class", type=int, default=200,
                    help="training questions per class, as --per-class in the probe")
    ap.add_argument("--n-layers", type=int, default=None,
                    help="truncate the backbone; omit to keep the full stack, "
                         "which is what the reported rank-64 run did")
    ap.add_argument("--seeds", type=int, default=5,
                    help="how many candidate fits to train. The winner is "
                         "chosen on the hand-written dev half and nothing else")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--dev-fraction", type=float, default=0.25)
    ap.add_argument("--split", default="template_disjoint")
    ap.add_argument("--allow-nonconvergence", action="store_true",
                    help="keep a candidate whose convergence gate failed; for "
                         "diagnosis only, never for the demo")
    ap.add_argument("--keep-candidates", action="store_true",
                    help="leave the losing fits on disk under candidates/")
    ap.add_argument("--ensemble", action="store_true",
                    help="keep every converged fit and average them at "
                         "inference, over one shared frozen backbone, instead "
                         "of shipping a single fit chosen on dev")
    args = ap.parse_args(argv)

    from chartgen.router.datagen import generate
    from chartgen.router.finetune import ConvergenceFailure, FinetunedArm
    from chartgen.router.saved import ADAPTER_DIR, MANIFEST_NAME, save_trained
    from chartgen.router.splits import make_split

    settings = Settings.load()
    threshold = settings.clarify_threshold
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    candidates_dir = out_dir / "candidates"

    if args.seeds < 1:
        print("--seeds must be at least 1", file=sys.stderr)
        return 2

    reference = build_config(args, args.first_seed, settings)
    print("=" * 74)
    print("demo router")
    print("=" * 74)
    print(f"  backbone        {reference.model_name}")
    print(f"  config          {reference.tag()}")
    print(f"  trained on      template corpus, {args.per_class} per class")
    print(f"  candidates      {args.seeds} fits, seeds "
          f"{args.first_seed}..{args.first_seed + args.seeds - 1}")
    print(f"  selection       best dev free answered_correctly, then dev free "
          f"accuracy")
    print(f"  clarify at      {threshold}")
    print(f"  out             {out_dir}")
    print()

    started = time.time()
    results: list[dict] = []
    for i in range(args.seeds):
        seed = args.first_seed + i
        config = build_config(args, seed, settings)
        examples = generate(n_per_class=args.per_class, seed=seed)
        split = make_split(examples, args.split, args.dev_fraction, seed)

        print(f"  seed {seed}  train {len(split.train)} dev {len(split.dev)}",
              flush=True)
        arm = FinetunedArm(config=config,
                           strict_gate=not args.allow_nonconvergence)
        try:
            history = arm.fit(split.train, split.dev)
        except ConvergenceFailure as exc:
            print(f"    gate FAILED, candidate discarded: {exc}")
            free_gpu(arm)
            results.append({"seed": seed, "converged": False, "reason": str(exc)})
            continue

        dev = breakdown(arm, "dev", threshold)
        test = breakdown(arm, "test", threshold)
        target = candidates_dir / f"seed{seed}"
        if target.exists():
            shutil.rmtree(target)
        manifest = save_trained(
            arm.trainer, target,
            config=config,
            trained_on=f"template/{args.per_class}-per-class/seed{seed}",
            n_train=len(split.train),
            metrics={
                "split": "test",
                "free": round(test["free"]["accuracy"], 4),
                "frame": round(test["frame"]["accuracy"], 4),
                "gap": round(test["gap"], 4),
                "free_answered": round(test["free"]["answered_correctly"], 4),
                "textual_free": round(test["cells"]["textual/free"]["accuracy"], 4),
                "worst_cell": test["worst_cell"],
                "worst_cell_value": round(test["worst_cell_value"], 4),
                "dev_free": round(dev["free"]["accuracy"], 4),
                "selected_on": "dev free answered_correctly",
                "seeds_tried": args.seeds,
            },
            note="demo router; reported configuration, fit chosen on dev",
        )
        print(f"    {history.get('fit_seconds', 0):5.1f}s  "
              f"dev  {free_vs_frame_line(dev)}")
        print(f"            test {free_vs_frame_line(test)}")
        results.append({
            "seed": seed, "converged": True, "dir": str(target),
            "dev": {k: v for k, v in dev.items() if k != "per_question"},
            "test": {k: v for k, v in test.items() if k != "per_question"},
            "history": {k: v for k, v in history.items()
                        if k not in ("per_question",)},
            "manifest": manifest.describe(),
        })
        free_gpu(arm)

    good = [r for r in results if r.get("converged")]
    if not good:
        print("\n  no candidate converged. Nothing saved.", file=sys.stderr)
        return 1

    # ---------------------------------------------------------------- select
    def key(r):
        return (r["dev"]["free"]["answered_correctly"],
                r["dev"]["free"]["accuracy"])

    winner = max(good, key=key)

    print()
    print("  candidates")
    print("  " + "-" * 72)
    print(f"  {'seed':>5}  {'DEV free':>9}  {'dev answ':>9}  "
          f"{'test free':>9}  {'test t/free':>11}  pick")
    for r in sorted(good, key=lambda r: r["seed"]):
        mark = "  <-- selected on dev" if r is winner else ""
        print(f"  {r['seed']:>5}  "
              f"{r['dev']['free']['accuracy']:>9.4f}  "
              f"{r['dev']['free']['answered_correctly']:>9.4f}  "
              f"{r['test']['free']['accuracy']:>9.4f}  "
              f"{r['test']['cells']['textual/free']['accuracy']:>11.4f}"
              f"{mark}")
    spread = [r["test"]["free"]["accuracy"] for r in good]
    print(f"\n  test free across {len(good)} fits: "
          f"min {min(spread):.4f}  max {max(spread):.4f}  "
          f"mean {sum(spread) / len(spread):.4f}")
    print("  Selection used the dev columns only. The test columns are printed")
    print("  for every candidate so the spread is visible, and the winner was")
    print("  not chosen using them.")

    # -------------------------------------------------------------- ensemble
    if args.ensemble:
        return _finish_ensemble(args, good, out_dir, candidates_dir, reference,
                                threshold, results, started)

    # --------------------------------------------------------------- promote
    src = Path(winner["dir"])
    for name in (ADAPTER_DIR, MANIFEST_NAME):
        dst = out_dir / name
        if dst.exists():
            shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src / ADAPTER_DIR), str(out_dir / ADAPTER_DIR))
    shutil.move(str(src / MANIFEST_NAME), str(out_dir / MANIFEST_NAME))
    shutil.rmtree(src, ignore_errors=True)

    if not args.keep_candidates:
        removed = 0
        for r in good:
            d = Path(r["dir"])
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        shutil.rmtree(candidates_dir, ignore_errors=True)
        if removed:
            print(f"\n  removed {removed} losing candidate(s); "
                  f"--keep-candidates keeps them")

    w = winner["test"]
    print()
    print("  the demo router, measured once on the held-out test half")
    print("  " + "-" * 72)
    print(f"  {'':<22}{'this fit':>10}  {'reported':>10}   "
          f"{'reported range':>18}")
    rows = [
        ("free accuracy", w["free"]["accuracy"], REPORTED["free"],
         (REPORTED["free_min"], REPORTED["free_max"])),
        ("frame accuracy", w["frame"]["accuracy"], REPORTED["frame"], None),
        ("frame - free gap", w["gap"], REPORTED["gap"], None),
        ("textual/free", w["cells"]["textual/free"]["accuracy"],
         REPORTED["textual/free"],
         (REPORTED["textual/free_min"], REPORTED["textual/free_max"])),
    ]
    for name, got, ref, rng in rows:
        band = f"{rng[0]:.4f} to {rng[1]:.4f}" if rng else ""
        flag = ""
        if rng and not (rng[0] <= got <= rng[1]):
            flag = "   OUTSIDE the 100-seed range"
        print(f"  {name:<22}{got:>10.4f}  {ref:>10.4f}   {band:>18}{flag}")
    print()
    print(f"  with clarification applied at {threshold}: free "
          f"{w['free']['answered_correctly']:.4f} answered correctly, "
          f"{w['free']['clarify_rate']:.4f} asked back")
    print()
    print("  The reported column is a mean over 100 fits and stays the number")
    print("  to quote. This column is one fit, the one being shipped, chosen on")
    print("  dev. They are different quantities and neither replaces the other.")
    print()
    print(f"  saved     {out_dir}")
    print(f"  manifest  {winner['manifest']}")

    record = {
        "args": vars(args),
        "config": reference.tag(),
        "model_name": reference.model_name,
        "clarify_threshold": threshold,
        "selection_rule": "max dev free answered_correctly, tie-break dev free accuracy",
        "selected_seed": winner["seed"],
        "reported_reference": REPORTED,
        "candidates": results,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (out_dir / "training_record.json").write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"  record    {out_dir / 'training_record.json'}")
    print(f"  elapsed   {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

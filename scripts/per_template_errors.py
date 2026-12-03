#!/usr/bin/env python3
"""Where does each arm's advantage actually live? Per-template error rates.

WHY THIS EXISTS. arm_pooling_v2 established a sharp trade-off: the encoder wins
easy questions by +0.102 (23 of 24 decided seeds, p=0.0000) and the decoder wins
contrastive by +0.140 (21-3, p=0.0003), decomposing into numeric +0.2925 (16-2)
and textual +0.1813 (9-0) with NO difference on hybrid (12-6, p=0.2379).

The encoder's numbers on those two cells are 0.6800 and 0.8112 -- far BELOW the
~0.96 a TF-IDF bag-of-words control scores on the same cells (findings 003). So
this is not the decoder being clever; it is the encoder being specifically bad at
something a keyword model finds trivial, which needs an explanation.

THE HYPOTHESIS UNDER TEST. Look at what distinguishes those contrastive templates
from their easy counterparts. Many differ by an instruction-like surface marker
rather than by topic:

    "Skip the commentary and give me {company}'s {metric} for {year}"
    "Ignore the numbers. What is {company}'s stated position on {metric}?"
    "Describe {company}'s {metric} strategy without citing figures"

bge is trained for semantic similarity, which means trained to be INVARIANT to
exactly that. As retrieval queries, "What was X's revenue in 2020?" and "Skip the
commentary and give me X's revenue for 2020" should map to nearly the same
vector: they want the same document. That invariance is the encoder's entire
value proposition, and here it erases the distinction the label depends on. A
causal decoder has no such objective and keeps surface form in its hidden
states; TF-IDF keeps it trivially, because the markers are literal tokens.

If that is right, the decoder's edge should concentrate in templates whose
contrastive trick is an explicit instruction, and largely vanish in templates
that only swap a noun ("What was {company}'s {narrative_metric} expense?").

PREDICTION, recorded before running: decoder advantage on explicit-rejection
templates >> decoder advantage on noun-swap templates. If the advantage is flat
across those groups, the mechanism is wrong and the surface-form story should be
dropped rather than retold.

FAITHFULNESS. This script re-implements the train/predict loop because
run_router_experiment returns aggregate metrics and not per-example predictions.
A re-implementation that silently diverges would produce confident, wrong
per-template numbers, so it VALIDATES itself: with --runs pointing at the
registry it finds the recorded run for the same configuration and compares
per-seed accuracy. A mismatch is a hard failure, not a warning.

    python scripts/per_template_errors.py --seeds 25
    python scripts/per_template_errors.py --seeds 5 --no-validate
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _pin_gpu_from_argv(argv: list[str]) -> str | None:
    """Honour --gpu before torch can initialise CUDA.

    CUDA_VISIBLE_DEVICES has to be set before the first torch import, which
    happens on the chartgen import below this function. argparse runs inside
    main(), far too late -- by then torch has already chosen cuda:0.

    This is why the original version of this script loaded a model onto another
    user's GPU: there was nowhere late enough to put a --gpu flag and have it
    work, so the pinning had to move above the imports.
    """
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

from chartgen.router.train import ExperimentSpec  # noqa: E402

#: Taken from the experiment spec rather than written out, so a change there
#: cannot leave this diagnostic silently describing a different split.
DEV_FRACTION: float = ExperimentSpec().dev_fraction


# ---------------------------------------------------------------------------
# Grouping templates by the contrastive strategy their note describes.
# Derived from the note text rather than a hand-maintained list, so a template
# added later is classified automatically and the mapping is printed for audit.
# ---------------------------------------------------------------------------
def strategy_of(note: str, difficulty: str) -> str:
    if difficulty != "contrastive":
        return "easy"
    low = note.lower()
    if "explicit" in low:
        return "explicit-rejection"
    if "decoy" in low or "risk vocabulary" in low or "year present" in low:
        return "decoy"
    return "noun-swap"


def build_arm_predictions(
    examples, bank, layer, split_strategy, seed, dev_fraction, backend, max_epochs
):
    """One seed: split, fit, calibrate, predict. Mirrors run_router_experiment."""
    from chartgen.eval.calibration import apply_temperature, fit_temperature
    from chartgen.router.arms import (FeatureHeadArm, FeatureHeadConfig,
                                      labels_to_indices)
    from chartgen.router.head import HeadConfig
    from chartgen.router.splits import make_split

    cfg = HeadConfig(backend=backend, max_epochs=max_epochs, seed=seed)
    split = make_split(examples, strategy=split_strategy,
                       dev_fraction=dev_fraction, seed=seed)
    arm = FeatureHeadArm(bank=bank,
                         config=FeatureHeadConfig(layer=layer, head=cfg),
                         label=f"probe|L{layer}")
    arm.fit(split.train, split.dev)

    dev_questions = [e.question for e in split.dev]
    y_dev = labels_to_indices(split.dev)
    logits = arm.head.decision_function(arm._features(dev_questions))
    temperature = 1.0
    if len(split.dev) >= 20:
        temperature, _ = fit_temperature(logits, y_dev)
    pred = apply_temperature(logits, temperature).argmax(axis=1)
    return split.dev, np.asarray(y_dev), pred


def recorded_per_seed(runs_root: Path, experiment: str, want: dict[str, str],
                      corpus: str):
    """Per-seed accuracy of the matching recorded run.

    Returns (per_seed, run_id, error). A corpus mismatch is reported separately
    from "not found", because the two need opposite responses and conflating
    them would present a corpus change as a broken replication. Validating
    against records from another corpus is meaningless: different templates mean
    different questions mean different accuracies.
    """
    mismatched: list[tuple[str, str]] = []
    for path in sorted(runs_root.glob("*/record.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("experiment") != experiment:
            continue
        cfg = {k: str(v) for k, v in (data.get("config") or {}).items()}
        if not all(cfg.get(k) == v for k, v in want.items()):
            continue
        env = data.get("environment") or {}
        fp = env.get("corpus")
        record_corpus = str(fp.get("corpus")) if isinstance(fp, dict) else "unknown"
        if record_corpus != corpus:
            mismatched.append((path.parent.name, record_corpus))
            continue
        rows = (data.get("history") or {}).get("per_seed") or []
        out = {}
        for row in rows:
            if "seed" in row and "accuracy" in row:
                out[int(row["seed"])] = float(row["accuracy"])
        if out:
            return out, path.parent.name, None

    if mismatched:
        others = sorted({c for _, c in mismatched})
        return None, None, (
            f"the matching records are on a DIFFERENT CORPUS ({', '.join(others)}) "
            f"while this process generates {corpus}.\n"
            f"       Accuracies are not comparable across corpora, so they cannot "
            f"validate this replication.\n"
            f"       Re-run the sweep on the current corpus and point "
            f"--experiment at it, or pass --no-validate\n"
            f"       and treat the per-template numbers as unverified."
        )
    return None, None, "no recorded run matched this configuration."


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--split", default="template_disjoint_balanced")
    # Must match ExperimentSpec.dev_fraction, not a round number that looks
    # plausible. Using 0.2 against the real 0.25 made the replication diverge by
    # up to 10 accuracy points -- different dev set sizes entirely -- which the
    # validation check below caught.
    ap.add_argument("--dev-fraction", type=float, default=DEV_FRACTION)
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--runs", default="artifacts/runs")
    ap.add_argument("--experiment", default="arm_pooling_v2")
    ap.add_argument("--no-validate", action="store_true",
                    help="skip the check against recorded per-seed accuracy")
    # Declared so argparse accepts it; the value was already applied above,
    # before the imports, because that is the only point early enough to matter.
    ap.add_argument("--gpu", default=None,
                    help="physical GPU to pin (sets CUDA_VISIBLE_DEVICES). "
                         "Required on a multi-GPU machine.")
    # The two configurations compared in arm_pooling_v2, each at its own best.
    ap.add_argument("--decoder-layer", default="mean")
    ap.add_argument("--decoder-pooling", default="last")
    ap.add_argument("--encoder-layer", default="mean")
    ap.add_argument("--encoder-pooling", default="mean")
    args = ap.parse_args()

    from chartgen.config import Settings
    from chartgen.router.cache import FeatureCache, build_bank
    from chartgen.router.datagen import TEMPLATES, corpus_fingerprint, generate
    from chartgen.router.features import build_extractor

    settings = Settings.load()
    settings.ensure_dirs()
    if _PINNED_GPU is not None:
        print(f"pinned to physical GPU {_PINNED_GPU} "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})")
    try:
        device = settings.resolve_device()
    except RuntimeError as exc:
        print(f"\n{exc}")
        return 1
    cache = FeatureCache(settings.artifact_dir / "cache")

    examples = generate(n_per_class=args.per_class, seed=0)
    questions = [e.question for e in examples]
    fp = corpus_fingerprint()
    print(f"corpus {fp['corpus']}  ({fp['n_templates']} templates)  "
          f"{len(examples)} examples  split={args.split}  seeds={args.seeds}")

    note_of = {t.id: t.note for t in TEMPLATES}
    diff_of = {t.id: t.difficulty for t in TEMPLATES}
    label_of = {t.id: t.label.value for t in TEMPLATES}

    arms_spec = {
        "decoder": dict(kind="decoder", model=settings.router_decoder,
                        pooling=args.decoder_pooling, layer=args.decoder_layer),
        "encoder": dict(kind="encoder", model=settings.embed_model,
                        pooling=args.encoder_pooling, layer=args.encoder_layer),
    }

    # ------------------------------------------------------------------
    # Validate BEFORE building anything. The registry check needs no features,
    # while a decoder bank is a full forward pass over every question -- so
    # checking second meant burning a Qwen2.5-1.5B pass and then aborting
    # because the sweep had not been run yet. Cheap checks first.
    # ------------------------------------------------------------------
    if not args.no_validate:
        wanted: dict[str, dict[str, str]] = {}
        for arm_name, spec in arms_spec.items():
            wanted[arm_name] = {
                "arm": arm_name, "pooling": spec["pooling"],
                "layer": str(spec["layer"]), "split": args.split,
                "per_class": str(args.per_class),
            }
        missing = False
        for arm_name, want in wanted.items():
            rec, run_id, error = recorded_per_seed(
                Path(args.runs), args.experiment, want, fp["corpus"])
            if rec is None:
                print(f"  !! cannot validate {arm_name}: {error}")
                missing = True
            else:
                shared = len(set(rec) & set(range(args.seeds)))
                print(f"  {arm_name}: will validate against {run_id} "
                      f"({shared} shared seeds)")
        if missing:
            print(f"\nNothing was computed. Run the sweep for experiment "
                  f"{args.experiment!r} on corpus {fp['corpus']} first, or pass "
                  f"--no-validate\nto proceed with unverified per-template "
                  f"numbers.")
            return 1

    # template_id -> arm -> [correct, total]
    tally: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"decoder": [0, 0], "encoder": [0, 0]})
    overall: dict[str, list[float]] = {"decoder": [], "encoder": []}

    for arm_name, spec in arms_spec.items():
        extractor = build_extractor(
            spec["kind"], model_name=spec["model"], pooling=spec["pooling"],
            device=device, batch_size=16)
        print(f"\n{arm_name}: {extractor.name}  layer={spec['layer']}")
        bank = build_bank(extractor, questions, cache, show_progress=True)

        layer = spec["layer"]
        layer_arg: Any = layer if layer == "mean" else int(layer)

        per_seed_acc: dict[int, float] = {}
        for seed in range(args.seeds):
            dev, y_true, y_pred = build_arm_predictions(
                examples, bank, layer_arg, args.split, seed,
                args.dev_fraction, args.backend, args.max_epochs)
            correct = (y_true == y_pred)
            per_seed_acc[seed] = float(correct.mean())
            overall[arm_name].append(per_seed_acc[seed])
            for example, ok in zip(dev, correct):
                cell = tally[example.template_id][arm_name]
                cell[0] += int(ok)
                cell[1] += 1

        # --- faithfulness check against the recorded run -------------------
        if not args.no_validate:
            want = {"arm": arm_name, "pooling": spec["pooling"],
                    "layer": str(spec["layer"]), "split": args.split,
                    "per_class": str(args.per_class)}
            rec, run_id, error = recorded_per_seed(
                Path(args.runs), args.experiment, want, fp["corpus"])
            if rec is None:
                print(f"  !! cannot validate {arm_name}: {error}")
                return 1
            shared = sorted(set(rec) & set(per_seed_acc))
            if not shared:
                print(f"  !! recorded run {run_id} shares no seeds; cannot validate.")
                return 1
            deltas = [abs(rec[s] - per_seed_acc[s]) for s in shared]
            worst = max(deltas)
            print(f"  validation vs recorded run {run_id}: {len(shared)} shared "
                  f"seeds, max |delta| = {worst:.6f}")
            if worst > 1e-9:
                print(f"  !! REPLICATION MISMATCH. This script's training loop has "
                      f"diverged from run_router_experiment, so its per-template "
                      f"numbers cannot be trusted. Worst seeds:")
                for s in sorted(shared, key=lambda s: -abs(rec[s] - per_seed_acc[s]))[:5]:
                    print(f"       seed {s}: recorded {rec[s]:.6f} "
                          f"vs replicated {per_seed_acc[s]:.6f}")
                return 1
            print("  replication exact")

    # --- report ------------------------------------------------------------
    def acc(cell):
        return cell[0] / cell[1] if cell[1] else float("nan")

    print(f"\n{'':<28} {'decoder':>9} {'encoder':>9} {'delta':>9} {'n/seed':>7}")
    print("-" * 66)
    print(f"{'OVERALL (dev accuracy)':<28} "
          f"{np.mean(overall['decoder']):>9.4f} "
          f"{np.mean(overall['encoder']):>9.4f} "
          f"{np.mean(overall['decoder']) - np.mean(overall['encoder']):>+9.4f}")

    # Grouped by contrastive strategy -- the actual test of the hypothesis.
    groups: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(
        lambda: {"decoder": [0, 0], "encoder": [0, 0]})
    for tid, arms in tally.items():
        key = (label_of.get(tid, "?"),
               strategy_of(note_of.get(tid, ""), diff_of.get(tid, "easy")))
        for arm_name in ("decoder", "encoder"):
            groups[key][arm_name][0] += arms[arm_name][0]
            groups[key][arm_name][1] += arms[arm_name][1]

    print(f"\nBY CONTRASTIVE STRATEGY  (delta > 0 means the decoder is ahead)")
    print(f"{'':<28} {'decoder':>9} {'encoder':>9} {'delta':>9} {'n':>7}")
    print("-" * 66)
    strategy_totals: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"decoder": [0, 0], "encoder": [0, 0]})
    for (lab, strat) in sorted(groups):
        cell = groups[(lab, strat)]
        d, e = acc(cell["decoder"]), acc(cell["encoder"])
        print(f"{lab + '/' + strat:<28} {d:>9.4f} {e:>9.4f} {d - e:>+9.4f} "
              f"{cell['decoder'][1]:>7}")
        for arm_name in ("decoder", "encoder"):
            strategy_totals[strat][arm_name][0] += cell[arm_name][0]
            strategy_totals[strat][arm_name][1] += cell[arm_name][1]

    print(f"\nSTRATEGY TOTALS (all labels pooled) -- this is the prediction test")
    print(f"{'':<28} {'decoder':>9} {'encoder':>9} {'delta':>9} {'n':>7}")
    print("-" * 66)
    for strat in sorted(strategy_totals):
        cell = strategy_totals[strat]
        d, e = acc(cell["decoder"]), acc(cell["encoder"])
        print(f"{strat:<28} {d:>9.4f} {e:>9.4f} {d - e:>+9.4f} "
              f"{cell['decoder'][1]:>7}")

    print(f"\nPER TEMPLATE, contrastive only, by decoder advantage")
    print(f"{'':<30} {'decoder':>9} {'encoder':>9} {'delta':>9}  strategy")
    print("-" * 78)
    rows = []
    for tid, arms in tally.items():
        if diff_of.get(tid) != "contrastive":
            continue
        d, e = acc(arms["decoder"]), acc(arms["encoder"])
        rows.append((d - e, tid, d, e, strategy_of(note_of.get(tid, ""), "contrastive")))
    for delta, tid, d, e, strat in sorted(rows, reverse=True):
        print(f"{tid:<30} {d:>9.4f} {e:>9.4f} {delta:>+9.4f}  {strat}")

    print("\nThe prediction was: explicit-rejection delta >> noun-swap delta.")
    print("If those two are similar, the surface-form mechanism is wrong and the")
    print("story should be dropped rather than retold with different wording.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

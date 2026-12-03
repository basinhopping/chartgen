#!/usr/bin/env python
"""Settle, in under a minute, the things the test suite cannot.

``tests/test_finetune_arm.py`` covers everything around training by driving a
torch-free fake through the same protocol. What it cannot cover is whether
transformers and peft behave as documented, because the sandbox the code was
written in has no network and therefore no torch.

Three of those assumptions are load-bearing, and each fails in a way that
produces plausible wrongness rather than an error:

1. **Qwen has no pad token.** It must be set on the tokenizer *and* on
   ``model.config.pad_token_id``. Sequence classification on a decoder locates
   the last real token by scanning for the pad id; without it, the call raises,
   and with it set in only one of the two places the behaviour depends on
   transformers' version.
2. **Padding must be on the right.** ``Qwen2ForSequenceClassification`` reads
   the last non-pad position. Left-padding makes it read a pad token, which
   gives a model that trains to a loss curve that looks fine and classifies on
   nothing.
3. **LoRA must leave the classification head trainable.** ``get_peft_model``
   freezes the base model, and whether ``score`` survives depends on
   ``task_type=SEQ_CLS`` being honoured. If it does not, the head stays at its
   random initialisation and the whole sweep reports chance.

It also **measures** one epoch so the sweep's duration stops being an estimate.

    python scripts/finetune_smoke.py --gpu 3
    python scripts/finetune_smoke.py --gpu 3 --model Qwen/Qwen2.5-0.5B --n-layers 8
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _pin_gpu(argv: list[str]) -> None:
    for i, token in enumerate(argv):
        if token == "--gpu" and i + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
            return
        if token.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = token.split("=", 1)[1]
            return


_pin_gpu(sys.argv[1:])

import numpy as np  # noqa: E402

from chartgen.router.finetune import (  # noqa: E402
    FinetuneConfig,
    FinetunedArm,
    PeftTrainer,
    check_convergence,
)
from chartgen.router.labels import LABEL_NAMES, NUM_LABELS  # noqa: E402

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))
    marker = {PASS: "ok  ", FAIL: "FAIL", WARN: "WARN"}[status]
    print(f"  {marker}  {name}" + (f"\n          {detail}" if detail else ""), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--mode", default="lora", choices=["lora", "full", "head_only"])
    ap.add_argument("--n-layers", type=int, default=None,
                    help="truncate the backbone, to test that path too")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--per-class", type=int, default=24,
                    help="generated examples per class for the timing measurement")
    ap.add_argument("--gpu", default=None)
    args = ap.parse_args(argv)

    print("=" * 78)
    print(f"FINE-TUNE SMOKE  model={args.model}  mode={args.mode}  "
          f"n_layers={args.n_layers}")
    print("=" * 78)

    # ------------------------------------------------------------ 0. imports
    print("\n[deps] the three packages this needs")
    try:
        import torch
        import transformers
        record(PASS, "torch and transformers import",
               f"torch {torch.__version__}, transformers {transformers.__version__}")
    except Exception as exc:
        record(FAIL, "torch and transformers import", f"{type(exc).__name__}: {exc}")
        print("\ninstall with: pip install -e '.[models]'")
        return 1
    if args.mode == "lora":
        try:
            import peft
            record(PASS, "peft imports", f"peft {peft.__version__}")
        except Exception as exc:
            record(FAIL, "peft imports", f"{type(exc).__name__}: {exc}")
            print("\ninstall with: pip install peft")
            return 1

    print(f"  cuda available: {torch.cuda.is_available()}  "
          f"visible: {os.environ.get('CUDA_VISIBLE_DEVICES')}  "
          f"count: {torch.cuda.device_count()}")

    config = FinetuneConfig(
        model_name=args.model, mode=args.mode, n_layers=args.n_layers,
        epochs=args.epochs, batch_size=8, lr=2e-4,
    ).validate()

    # ------------------------------------------------------- 1. build checks
    print("\n[build] the three assumptions the test suite cannot reach")
    trainer = PeftTrainer()
    try:
        model, tokenizer = trainer._build(config)
    except Exception as exc:
        record(FAIL, "model and tokenizer build", f"{type(exc).__name__}: {exc}")
        return 1
    record(PASS, "model and tokenizer build")

    # 1. pad token, in both places
    if tokenizer.pad_token_id is None:
        record(FAIL, "tokenizer has a pad token", "pad_token_id is None")
    elif model.config.pad_token_id != tokenizer.pad_token_id:
        record(FAIL, "model.config.pad_token_id matches the tokenizer",
               f"model says {model.config.pad_token_id}, "
               f"tokenizer says {tokenizer.pad_token_id}")
    else:
        record(PASS, "pad token set on both tokenizer and model config",
               f"id={tokenizer.pad_token_id} ({tokenizer.pad_token!r})")

    # 2. padding side
    if tokenizer.padding_side != "right":
        record(FAIL, "padding side is right",
               f"padding_side={tokenizer.padding_side!r}; the classifier would "
               f"read a pad position as the last token")
    else:
        record(PASS, "padding side is right")

    # 3. the classification head is trainable
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    head = [n for n in trainable if "score" in n or "classifier" in n]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not trainable:
        record(FAIL, "something is trainable", "every parameter is frozen")
    elif not head:
        record(FAIL, "the classification head is trainable",
               "no 'score'/'classifier' parameter requires grad; the head would "
               "stay at its random initialisation and every run would report "
               "chance accuracy")
    else:
        record(PASS, "the classification head is trainable",
               f"{len(head)} head tensor(s), e.g. {head[0]}")
    print(f"        trainable {n_train:,} of {n_total:,} params "
          f"({n_train / max(1, n_total):.3%})")

    # label order pinned
    if list(model.config.id2label.values())[:NUM_LABELS] == list(LABEL_NAMES):
        record(PASS, "logit columns are pinned to LABEL_ORDER",
               f"{model.config.id2label}")
    else:
        record(FAIL, "logit columns are pinned to LABEL_ORDER",
               f"id2label is {model.config.id2label}, expected {LABEL_NAMES}")

    if args.n_layers is not None:
        depth = len(model.model.layers) if hasattr(model, "model") else None
        base = model
        while hasattr(base, "base_model"):
            base = base.base_model
        try:
            depth = len(base.model.layers)
        except Exception:
            pass
        if depth == args.n_layers:
            record(PASS, f"backbone truncated to {args.n_layers} layers")
        else:
            record(WARN, "backbone truncation", f"found depth {depth}")

    # --------------------------------------------- 2. it actually learns
    print("\n[train] a real but tiny run, on generated questions")
    from chartgen.router.datagen import generate
    from chartgen.router.splits import make_split

    examples = generate(n_per_class=args.per_class, seed=0)
    split = make_split(examples, "template_disjoint", 0.25, 0)
    print(f"  {len(split.train)} train, {len(split.dev)} dev")

    arm = FinetunedArm(config=config, strict_gate=False)
    started = time.time()
    try:
        history = arm.fit(split.train, split.dev)
    except Exception as exc:
        import traceback

        record(FAIL, "fit completes", f"{type(exc).__name__}: {exc}")
        print(traceback.format_exc()[-2500:])
        return 1
    elapsed = time.time() - started
    record(PASS, "fit completes", f"{elapsed:.1f}s for {config.epochs} epochs")

    losses = history["epoch_losses"]
    dev = history["epoch_dev_accuracy"]
    print(f"        loss  {' -> '.join(f'{x:.4f}' for x in losses)}")
    print(f"        dev   {' -> '.join(f'{x:.4f}' for x in dev)}")

    gate = history["gate"]
    if gate["passed"]:
        record(PASS, "the convergence gate passes",
               f"loss fell {gate['loss_drop_fraction']:.1%}, "
               f"best dev {gate.get('dev_best', float('nan')):.4f}")
    else:
        record(FAIL, "the convergence gate passes", "; ".join(gate["reasons"]))

    probs = arm.predict_proba([e.question for e in split.dev[:8]])
    if probs.shape == (8, NUM_LABELS) and np.allclose(probs.sum(axis=1), 1.0):
        record(PASS, "predict_proba shape and normalisation",
               f"shape {probs.shape}, rows sum to 1")
    else:
        record(FAIL, "predict_proba shape and normalisation",
               f"shape {probs.shape}, sums {probs.sum(axis=1)[:3]}")

    # ------------------------------------------------------ 3. extrapolate
    print("\n[cost] what a sweep would actually take")
    per_epoch = elapsed / max(1, config.epochs)
    print(f"  measured {per_epoch:.1f}s per epoch at per_class={args.per_class} "
          f"({len(split.train)} examples)")
    for n_configs, n_seeds, n_epochs in ((8, 25, 3), (8, 25, 6), (18, 25, 3)):
        # Training scales with examples x epochs; the per_class the sweep uses
        # is larger, so scale by the ratio.
        scale = 200 / args.per_class
        hours = n_configs * n_seeds * n_epochs * per_epoch * scale / 3600
        print(f"    {n_configs:>2} configs x {n_seeds} seeds x {n_epochs} epochs "
              f"at per_class=200  ~{hours:.1f} h")
    print("  (scaled from the measurement above, so it is an extrapolation, not a guess)")

    # --------------------------------------------------------- summary
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for status, name, _ in results:
        print(f"  {status:<4}  {name}")
    failures = [r for r in results if r[0] == FAIL]
    print(f"\n  PASS={sum(1 for r in results if r[0] == PASS)}  "
          f"WARN={sum(1 for r in results if r[0] == WARN)}  FAIL={len(failures)}")
    if failures:
        print("\n  Do not start a sweep. Fix these first:")
        for _, name, detail in failures:
            print(f"    - {name}: {detail}")
    else:
        print("\n  Everything the test suite could not reach is verified. "
              "A sweep is safe to start.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

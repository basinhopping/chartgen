"""One router experiment: features in, metrics out.

``run_router_experiment`` is the unit everything else composes. ``run_seeds``
calls it five times; the sweep calls it across layers and training-set sizes; the
CLI calls it once. It always does the same seven things in the same order, which
is what makes runs comparable:

    1. convergence gate   (refuses to continue on a broken pipeline)
    2. split              (template-disjoint by default)
    3. subsample          (for the training-set-size sweep)
    4. features           (from cache)
    5. train the head
    6. calibrate on dev   (temperature scaling, fitted held-out)
    7. evaluate           (accuracy, macro-F1, per-subset, ECE, thresholds)

The convergence gate
--------------------
Before any full training run, the head is trained on 50 examples with
regularisation disabled and must reach ~100% training accuracy with loss near
zero. A model that cannot overfit fifty examples has a broken pipeline:
misaligned labels, features cached against the wrong dataset, a learning rate off
by orders of magnitude. More data will not fix any of those, and a full run would
produce a plausible mediocre number instead of an error.

This was an explicit requirement for the project plan, and it is implemented as a
precondition rather than a separate script you have to remember to run: by
default ``run_router_experiment`` refuses to proceed when the gate fails.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chartgen.eval.calibration import (
    apply_temperature,
    calibration_report,
    fit_temperature,
    threshold_analysis,
)
from chartgen.eval.metrics import classify_report
from chartgen.router.arms import FeatureBank, FeatureHeadArm, FeatureHeadConfig, labels_to_indices
from chartgen.router.datagen import Example
from chartgen.router.head import HeadConfig, LinearHead
from chartgen.router.labels import LABEL_NAMES
from chartgen.router.splits import make_split, subsample


class ConvergenceGateFailed(RuntimeError):
    """The head could not overfit a tiny subset, so the pipeline is broken."""


@dataclass
class GateResult:
    passed: bool
    train_accuracy: float
    final_loss: float
    n_examples: int
    epochs_run: int
    threshold_accuracy: float
    threshold_loss: float
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "train_accuracy": round(self.train_accuracy, 6),
            "final_loss": round(self.final_loss, 8),
            "n_examples": self.n_examples,
            "epochs_run": self.epochs_run,
            "threshold_accuracy": self.threshold_accuracy,
            "threshold_loss": self.threshold_loss,
            "message": self.message,
        }


def convergence_gate(
    X: np.ndarray,
    y: np.ndarray,
    n_examples: int = 50,
    *,
    min_accuracy: float = 0.98,
    max_loss: float = 0.05,
    lr: float = 1e-2,
    max_epochs: int = 800,
    seed: int = 0,
    backend: str = "numpy",
) -> GateResult:
    """Train on a tiny subset with regularisation off and check it memorises it.

    Regularisation is disabled on purpose: weight decay and dropout both *prevent*
    memorisation, so leaving them on would make a passing pipeline look broken.

    ``min_accuracy`` is 0.98 rather than 1.0 because a subset can contain two
    identical feature vectors with different labels, which is unmemorisable and
    not a bug. If the gate fails just short of threshold, check for duplicate
    questions before suspecting the pipeline.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n = min(n_examples, X.shape[0])

    # Stratify the subset so every class is represented; an accidental
    # single-class subset is trivially memorisable and the gate would pass
    # vacuously.
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        picked.extend(idx[: max(1, n // len(np.unique(y)))].tolist())
    if len(picked) < n:
        rest = [i for i in range(X.shape[0]) if i not in set(picked)]
        rng.shuffle(rest)
        picked.extend(rest[: n - len(picked)])
    picked = picked[:n]

    head = LinearHead(
        HeadConfig(
            lr=lr,
            weight_decay=0.0,
            dropout=0.0,
            max_epochs=max_epochs,
            patience=10**9,
            standardize=True,
            seed=seed,
            backend=backend,
        )
    )
    hist = head.fit(X[picked], y[picked])
    acc = float(hist["final_train_acc"])
    loss = float(hist["train_loss"][-1])
    passed = acc >= min_accuracy and loss <= max_loss

    if passed:
        message = (
            f"gate passed: memorised {len(picked)} examples "
            f"(accuracy {acc:.4f}, loss {loss:.6f})"
        )
    else:
        reasons = []
        if acc < min_accuracy:
            reasons.append(f"accuracy {acc:.4f} < {min_accuracy}")
        if loss > max_loss:
            reasons.append(f"loss {loss:.6f} > {max_loss}")
        message = (
            f"gate FAILED on {len(picked)} examples ({'; '.join(reasons)}). "
            f"A linear head should memorise this trivially. Check, in order: "
            f"(1) labels aligned with feature rows -- is the FeatureBank built "
            f"from the same question list and order as the labels? "
            f"(2) features not all-zero or constant -- inspect X.std(axis=0). "
            f"(3) duplicate questions with conflicting labels. "
            f"(4) learning rate: {lr} may be too small for these feature scales. "
            f"More training data will not fix any of these."
        )

    return GateResult(
        passed=passed,
        train_accuracy=acc,
        final_loss=loss,
        n_examples=len(picked),
        epochs_run=int(hist["epochs_run"]),
        threshold_accuracy=min_accuracy,
        threshold_loss=max_loss,
        message=message,
    )


@dataclass
class ExperimentSpec:
    """Everything that defines one router run."""

    arm: str = "decoder"
    layer: Any = -1
    split: str = "template_disjoint"
    dev_fraction: float = 0.25
    #: None means "all available training examples".
    n_train: int | None = None
    seed: int = 0
    head: HeadConfig = field(default_factory=HeadConfig)
    calibrate: bool = True
    run_gate: bool = True
    gate_n: int = 50
    enforce_gate: bool = True
    clarify_thresholds: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "layer": str(self.layer),
            "split": self.split,
            "dev_fraction": self.dev_fraction,
            "n_train": self.n_train,
            "seed": self.seed,
            "calibrate": self.calibrate,
            "head": self.head.to_dict(),
        }


def run_router_experiment(
    examples: list[Example],
    bank: FeatureBank,
    spec: ExperimentSpec | None = None,
) -> dict[str, Any]:
    """Run one configuration and return a flat-ish metrics dict.

    The top-level numeric keys are deliberately flat so ``run_seeds`` can
    aggregate them without knowing anything about the structure.
    """
    spec = spec or ExperimentSpec()
    started = time.perf_counter()
    cfg = HeadConfig(**{**spec.head.to_dict(), "seed": spec.seed})

    # --- split -------------------------------------------------------------
    split = make_split(
        examples, strategy=spec.split, dev_fraction=spec.dev_fraction, seed=spec.seed
    )
    train_rows = split.train
    if spec.n_train is not None and spec.n_train < len(train_rows):
        train_rows = subsample(train_rows, spec.n_train, seed=spec.seed)

    arm = FeatureHeadArm(
        bank=bank,
        config=FeatureHeadConfig(layer=spec.layer, head=cfg),
        label=f"{spec.arm}|L{spec.layer}",
    )

    # --- convergence gate --------------------------------------------------
    gate: GateResult | None = None
    if spec.run_gate:
        X_gate = arm._features([e.question for e in train_rows])
        y_gate = labels_to_indices(train_rows)
        gate = convergence_gate(
            X_gate, y_gate, n_examples=spec.gate_n, seed=spec.seed, backend=cfg.backend
        )
        if not gate.passed and spec.enforce_gate:
            raise ConvergenceGateFailed(gate.message)

    # --- train -------------------------------------------------------------
    history = arm.fit(train_rows, split.dev)

    # --- calibrate on dev (held out from the head's training) --------------
    dev_questions = [e.question for e in split.dev]
    y_dev = labels_to_indices(split.dev)
    dev_logits = arm.head.decision_function(arm._features(dev_questions))
    temperature = 1.0
    temp_info: dict[str, Any] = {}
    if spec.calibrate and len(split.dev) >= 20:
        temperature, temp_info = fit_temperature(dev_logits, y_dev)
        arm.head.temperature = temperature

    probs = apply_temperature(dev_logits, temperature)
    pred = probs.argmax(axis=1)

    # --- evaluate ----------------------------------------------------------
    #
    # Difficulty AND label, separately and crossed. Difficulty alone conflates
    # two things: hybrid supplies 117 of the 211 contrastive examples (55%), and
    # hybrid is also the intrinsically hardest label, being the one where both
    # specialists must fire and neither half alone is an answer. So
    # `acc_contrastive` has been measuring the hybrid class about as much as it
    # has been measuring difficulty, and an arm that looks better on "hard"
    # questions may simply be better on hybrid ones. The crossed cells tell
    # those apart.
    #
    # Cells can be small -- numeric/contrastive and textual/contrastive have 6
    # templates each -- so the `n` that classify_report records alongside each
    # subset accuracy is not optional detail. An accuracy over three examples is
    # not a measurement, and the flat n_* metrics below put that in the
    # comparison table instead of burying it in the record.
    subset_masks: dict[str, list[bool]] = {
        "easy": [e.difficulty == "easy" for e in split.dev],
        "contrastive": [e.difficulty == "contrastive" for e in split.dev],
    }
    dev_labels = sorted({str(e.label) for e in split.dev})
    for _lab in dev_labels:
        subset_masks[_lab] = [str(e.label) == _lab for e in split.dev]
        for _dif in ("easy", "contrastive"):
            subset_masks[f"{_dif}_{_lab}"] = [
                str(e.label) == _lab and e.difficulty == _dif for e in split.dev
            ]

    report = classify_report(y_dev, pred, subset_masks=subset_masks)
    calib = calibration_report(probs, y_dev)
    thresholds = threshold_analysis(probs, y_dev, spec.clarify_thresholds)

    def _sub_acc(name: str) -> float:
        return report.subsets.get(name, {}).get("accuracy", float("nan"))

    def _sub_n(name: str) -> float:
        # 0.0 rather than NaN: an absent cell held zero examples, because
        # classify_report skips a mask that selects nothing.
        return report.subsets.get(name, {}).get("n", 0.0)

    # Flat per-label and per-cell metrics. These do not enter index.csv
    # (index_row pulls a fixed set) but are aggregated across seeds with
    # intervals and are queryable via `compare.py --metrics`.
    per_label: dict[str, Any] = {}
    for _lab in ("numeric", "textual", "hybrid"):
        per_label[f"acc_{_lab}"] = _sub_acc(_lab)
        per_label[f"n_{_lab}"] = _sub_n(_lab)
        for _dif in ("easy", "contrastive"):
            per_label[f"acc_{_dif}_{_lab}"] = _sub_acc(f"{_dif}_{_lab}")
            per_label[f"n_{_dif}_{_lab}"] = _sub_n(f"{_dif}_{_lab}")

    out: dict[str, Any] = {
        # Flat metrics, aggregated across seeds.
        "accuracy": report.accuracy,
        "macro_f1": report.macro_f1,
        "balanced_accuracy": report.balanced_accuracy,
        "acc_easy": _sub_acc("easy"),
        "acc_contrastive": _sub_acc("contrastive"),
        "n_easy": _sub_n("easy"),
        "n_contrastive": _sub_n("contrastive"),
        **per_label,
        "ece_uniform": calib["ece_uniform"],
        "ece_quantile": calib["ece_quantile"],
        "brier": calib["brier"],
        "nll": calib["nll"],
        "mean_confidence": calib["mean_confidence"],
        "overconfidence": calib["overconfidence"],
        "temperature": temperature,
        "n_train": len(train_rows),
        "n_dev": len(split.dev),
        "epochs_run": int(history.get("epochs_run", 0)),
        "wall_seconds": time.perf_counter() - started,
        # Structured detail, kept out of the aggregation.
        "_report": report.to_dict(),
        "_calibration": calib,
        "_thresholds": thresholds,
        "_temperature_fit": temp_info,
        "_gate": gate.to_dict() if gate else None,
        "_history": {k: v for k, v in history.items() if not k.startswith("_")},
        "_split_sizes": split.sizes(),
        "_label_balance": split.label_balance(),
        "_spec": spec.to_dict(),
        "_label_order": list(LABEL_NAMES),
        "_confusion": report.confusion.tolist(),
    }
    return out


def gate_only(
    examples: list[Example],
    bank: FeatureBank,
    layer: Any = -1,
    n_examples: int = 50,
    seed: int = 0,
    backend: str = "numpy",
) -> GateResult:
    """Run just the convergence gate. Used by ``chartgen gate`` and CI."""
    arm = FeatureHeadArm(bank=bank, config=FeatureHeadConfig(layer=layer))
    X = arm._features([e.question for e in examples])
    y = labels_to_indices(examples)
    return convergence_gate(X, y, n_examples=n_examples, seed=seed, backend=backend)

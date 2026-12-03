"""Classification metrics.

Implemented directly rather than imported from sklearn for two reasons. The head
needs a macro-F1 for early stopping without taking a sklearn dependency, and
every number here is checked against sklearn in ``tests/test_metrics.py`` so the
implementation is verified rather than merely trusted.

A note on the arithmetic, because this is where hand-rolled metrics usually go
wrong. Precision is ``tp / (tp + fp)``, and the parentheses are not optional:
``tp / tp + fp`` evaluates as ``(tp / tp) + fp``, which returns a number that
looks plausible, is often greater than 1, and is wrong. Every denominator below
is parenthesised and the zero-denominator case is handled explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from chartgen.router.labels import LABEL_NAMES, NUM_LABELS


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], k: int = NUM_LABELS
) -> np.ndarray:
    """``C[i, j]`` = count of true class ``i`` predicted as ``j``."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    out = np.zeros((k, k), dtype=int)
    for t, p in zip(yt, yp):
        out[t, p] += 1
    return out


def _safe_div(num: float, den: float, when_zero: float = 0.0) -> float:
    return when_zero if den == 0 else num / den


@dataclass
class ClassMetrics:
    label: str
    support: int
    precision: float
    recall: float
    f1: float


@dataclass
class ClassificationReport:
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    weighted_f1: float
    balanced_accuracy: float
    per_class: list[ClassMetrics]
    confusion: np.ndarray
    n: int
    #: Accuracy on named subsets, e.g. {"contrastive": 0.63, "easy": 0.90}.
    subsets: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "accuracy": round(self.accuracy, 6),
            "macro_f1": round(self.macro_f1, 6),
            "macro_precision": round(self.macro_precision, 6),
            "macro_recall": round(self.macro_recall, 6),
            "weighted_f1": round(self.weighted_f1, 6),
            "balanced_accuracy": round(self.balanced_accuracy, 6),
            "per_class": [
                {
                    "label": c.label,
                    "support": c.support,
                    "precision": round(c.precision, 6),
                    "recall": round(c.recall, 6),
                    "f1": round(c.f1, 6),
                }
                for c in self.per_class
            ],
            "confusion": self.confusion.tolist(),
            "subsets": {
                name: {k: round(v, 6) for k, v in vals.items()}
                for name, vals in self.subsets.items()
            },
        }

    def table(self) -> str:
        """Human-readable block for a results doc."""
        lines = [
            f"{'class':10s} {'support':>8s} {'precision':>10s} {'recall':>8s} {'f1':>8s}",
            "-" * 48,
        ]
        for c in self.per_class:
            lines.append(
                f"{c.label:10s} {c.support:8d} {c.precision:10.4f} {c.recall:8.4f} {c.f1:8.4f}"
            )
        lines.append("-" * 48)
        lines.append(
            f"{'macro':10s} {self.n:8d} {self.macro_precision:10.4f} "
            f"{self.macro_recall:8.4f} {self.macro_f1:8.4f}"
        )
        lines.append(f"accuracy {self.accuracy:.4f}   balanced {self.balanced_accuracy:.4f}")
        if self.subsets:
            lines.append("")
            for name, vals in sorted(self.subsets.items()):
                acc = vals.get("accuracy", float("nan"))
                n = int(vals.get("n", 0))
                lines.append(f"  subset {name:14s} n={n:4d}  accuracy {acc:.4f}")
        return "\n".join(lines)


def classify_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    k: int = NUM_LABELS,
    label_names: Sequence[str] = LABEL_NAMES,
    subset_masks: dict[str, Sequence[bool]] | None = None,
) -> ClassificationReport:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    C = confusion_matrix(yt, yp, k)
    n = int(yt.shape[0])

    per_class: list[ClassMetrics] = []
    for c in range(k):
        tp = float(C[c, c])
        fp = float(C[:, c].sum() - tp)
        fn = float(C[c, :].sum() - tp)
        support = int(C[c, :].sum())
        # Zero-denominator convention, which deliberately differs from sklearn's
        # `zero_division` flag and matters for this project. sklearn applies one
        # value whenever a denominator is zero. That conflates two different
        # situations:
        #
        #   class absent AND never predicted  -> vacuously perfect, score 1.0
        #   class HAS support but never predicted -> the model refused to use a
        #       real class, which is a failure, so score 0.0
        #
        # sklearn(zero_division=1.0) scores the second case 1.0, which inflates
        # macro precision for exactly the failure this project is most likely to
        # hit: a router that never predicts HYBRID would report near-perfect
        # macro precision while being useless. Hence support decides precision's
        # fallback, not the denominator alone.
        #
        # Consequence: these numbers match sklearn(zero_division=0.0) whenever
        # every class has support, and match sklearn(zero_division=1.0) whenever
        # every class is also predicted at least once. They differ only in the
        # degenerate cases, by design. See tests/test_metrics.py.
        precision = _safe_div(tp, (tp + fp), 1.0 if support == 0 else 0.0)
        # Recall's denominator IS the support, so a zero denominator can only
        # mean the class is absent, which is vacuously perfect.
        recall = _safe_div(tp, (tp + fn), 1.0)
        # F1's denominator is zero only when the class is absent and unpredicted.
        f1 = _safe_div(2 * tp, (2 * tp + fp + fn), 1.0)
        per_class.append(ClassMetrics(str(label_names[c]), support, precision, recall, f1))

    supports = np.array([c.support for c in per_class], dtype=float)
    total = supports.sum()
    recalls = np.array([c.recall for c in per_class])

    report = ClassificationReport(
        accuracy=_safe_div(float(np.trace(C)), float(n)),
        macro_f1=float(np.mean([c.f1 for c in per_class])),
        macro_precision=float(np.mean([c.precision for c in per_class])),
        macro_recall=float(np.mean(recalls)),
        weighted_f1=float(
            np.sum(supports * np.array([c.f1 for c in per_class])) / total
        ) if total else 0.0,
        # Mean recall over classes that actually appear; averaging in a vacuous
        # 1.0 for an absent class would inflate it.
        balanced_accuracy=float(np.mean(recalls[supports > 0])) if (supports > 0).any() else 0.0,
        per_class=per_class,
        confusion=C,
        n=n,
    )

    if subset_masks:
        for name, mask in subset_masks.items():
            m = np.asarray(mask, dtype=bool)
            if m.shape[0] != n:
                raise ValueError(
                    f"subset {name!r} mask has length {m.shape[0]}, expected {n}"
                )
            if not m.any():
                continue
            sub_pred, sub_true = yp[m], yt[m]
            report.subsets[name] = {
                "n": float(int(m.sum())),
                "accuracy": float(np.mean(sub_pred == sub_true)),
                "macro_f1": float(
                    np.mean(
                        [
                            c.f1
                            for c in classify_report(sub_true, sub_pred, k, label_names).per_class
                        ]
                    )
                ),
            }
    return report

"""Calibration: does a reported confidence mean what it says?

This is load-bearing rather than ornamental. The orchestrator asks for
clarification when router confidence falls below a threshold, so the threshold is
only meaningful if confidence is calibrated. A router that reports 0.7 and is
right 95% of the time asks too often; one that reports 0.7 and is right 55% of
the time guesses when it should ask. Either way the user-facing behaviour is
wrong while accuracy looks fine, which is why ECE is reported next to accuracy
everywhere in this project.

Contents
--------
``expected_calibration_error``  ECE, equal-width or equal-mass bins
``reliability_curve``           the per-bin data behind the diagram
``brier_score``                 multiclass Brier, a proper scoring rule
``fit_temperature``             temperature scaling, fitted on held-out data
``calibration_report``          everything above, for a run record

Temperature scaling is the right tool for this project: it is a single parameter,
it cannot change which class is predicted (dividing logits by a positive scalar
preserves the argmax), and so it improves calibration without touching accuracy.
That property is what makes it safe to apply after the fact. It must be fitted on
data the head did not train on, otherwise it inherits the head's overconfidence
on its own training set and reports a flattering ECE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# ECE and friends
# ---------------------------------------------------------------------------


@dataclass
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        return abs(self.accuracy - self.mean_confidence)


def _top1(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2-D (n, k), got {probs.shape}")
    return probs.argmax(axis=1), probs.max(axis=1)


def reliability_curve(
    probs: np.ndarray,
    y_true: Sequence[int],
    n_bins: int = 15,
    strategy: str = "uniform",
) -> list[ReliabilityBin]:
    """Bin top-1 predictions by confidence.

    ``uniform`` uses equal-width bins, which is what most papers report.
    ``quantile`` uses equal-mass bins, which is more robust when confidences
    cluster near 1.0 and leave most uniform bins empty -- the usual situation for
    a model trained to convergence. Both are offered because the choice can move
    ECE noticeably, and a reported ECE without its binning scheme is ambiguous.
    """
    pred, conf = _top1(probs)
    y = np.asarray(y_true, dtype=int)
    if y.shape[0] != pred.shape[0]:
        raise ValueError(f"got {pred.shape[0]} predictions but {y.shape[0]} labels")
    correct = (pred == y).astype(np.float64)

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(conf, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.unique(edges)
    else:
        raise ValueError(f"strategy must be uniform|quantile, got {strategy!r}")

    bins: list[ReliabilityBin] = []
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        # Left-open, right-closed, with the first bin closed on both sides so
        # confidence exactly 0 is not dropped.
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(ReliabilityBin(lo, hi, 0, float("nan"), float("nan")))
            continue
        bins.append(
            ReliabilityBin(
                lo, hi, count,
                float(conf[mask].mean()),
                float(correct[mask].mean()),
            )
        )
    return bins


def expected_calibration_error(
    probs: np.ndarray,
    y_true: Sequence[int],
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Sample-weighted mean gap between confidence and accuracy."""
    bins = reliability_curve(probs, y_true, n_bins, strategy)
    n = sum(b.count for b in bins)
    if n == 0:
        return float("nan")
    return float(sum(b.count * b.gap for b in bins if b.count > 0) / n)


def maximum_calibration_error(
    probs: np.ndarray,
    y_true: Sequence[int],
    n_bins: int = 15,
    strategy: str = "uniform",
) -> float:
    """Worst single-bin gap. Catches a badly-calibrated region that ECE averages away."""
    bins = reliability_curve(probs, y_true, n_bins, strategy)
    gaps = [b.gap for b in bins if b.count > 0]
    return float(max(gaps)) if gaps else float("nan")


def brier_score(probs: np.ndarray, y_true: Sequence[int]) -> float:
    """Multiclass Brier score: mean squared error against the one-hot target.

    A proper scoring rule, unlike ECE, so it cannot be gamed by a model that
    reports a constant confidence. Lower is better.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    onehot = np.zeros_like(p)
    onehot[np.arange(y.shape[0]), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def negative_log_likelihood(probs: np.ndarray, y_true: Sequence[int]) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    return float(-np.mean(np.log(p[np.arange(y.shape[0]), y] + 1e-12)))


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _nll_at_temperature(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    return negative_log_likelihood(_softmax(logits / T), y)


def fit_temperature(
    logits: np.ndarray,
    y_true: Sequence[int],
    lo: float = 0.05,
    hi: float = 10.0,
    tol: float = 1e-4,
    max_iter: int = 200,
) -> tuple[float, dict[str, Any]]:
    """Find the temperature minimising NLL, by golden-section search.

    Golden section rather than gradient descent because the problem is
    one-dimensional and unimodal in T, the search needs no derivative, and it
    adds no dependency. It converges in a few dozen evaluations on a bracket this
    size, which is nothing next to computing the logits.

    IMPORTANT: ``logits``/``y_true`` must be held-out. Fitting temperature on the
    head's own training data reproduces its overconfidence and reports an ECE
    that is better than the deployed model's.
    """
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D, got {logits.shape}")
    if logits.shape[0] != y.shape[0]:
        raise ValueError(f"{logits.shape[0]} logit rows but {y.shape[0]} labels")

    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc = _nll_at_temperature(logits, y, c)
    fd = _nll_at_temperature(logits, y, d)
    iters = 0
    for _ in range(max_iter):
        iters += 1
        if abs(b - a) < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = _nll_at_temperature(logits, y, c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = _nll_at_temperature(logits, y, d)

    T = float((a + b) / 2.0)
    info = {
        "temperature": T,
        "iterations": iters,
        "nll_before": _nll_at_temperature(logits, y, 1.0),
        "nll_after": _nll_at_temperature(logits, y, T),
        "ece_before": expected_calibration_error(_softmax(logits), y),
        "ece_after": expected_calibration_error(_softmax(logits / T), y),
        "bracket": [lo, hi],
        "hit_bound": bool(T <= lo + 10 * tol or T >= hi - 10 * tol),
    }
    return T, info


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    if T <= 0:
        raise ValueError(f"temperature must be positive, got {T}")
    return _softmax(np.asarray(logits, dtype=np.float64) / T)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def calibration_report(
    probs: np.ndarray,
    y_true: Sequence[int],
    n_bins: int = 15,
) -> dict[str, Any]:
    """Everything calibration-related, for a run record."""
    pred, conf = _top1(probs)
    y = np.asarray(y_true, dtype=int)
    correct = pred == y
    return {
        "n": int(y.shape[0]),
        "accuracy": float(np.mean(correct)),
        "mean_confidence": float(np.mean(conf)),
        # Positive means overconfident, which is the usual direction.
        "overconfidence": float(np.mean(conf) - np.mean(correct)),
        "ece_uniform": expected_calibration_error(probs, y, n_bins, "uniform"),
        "ece_quantile": expected_calibration_error(probs, y, n_bins, "quantile"),
        "mce_uniform": maximum_calibration_error(probs, y, n_bins, "uniform"),
        "brier": brier_score(probs, y),
        "nll": negative_log_likelihood(probs, y),
        "n_bins": n_bins,
        "bins": [
            {
                "lo": round(b.lo, 4), "hi": round(b.hi, 4), "count": b.count,
                "mean_confidence": None if b.count == 0 else round(b.mean_confidence, 6),
                "accuracy": None if b.count == 0 else round(b.accuracy, 6),
            }
            for b in reliability_curve(probs, y, n_bins, "uniform")
        ],
    }


def threshold_analysis(
    probs: np.ndarray,
    y_true: Sequence[int],
    thresholds: Sequence[float] = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, Any]]:
    """What the clarification threshold actually buys, per candidate value.

    For each threshold: how often the system would ask instead of answering, and
    how accurate it is on the questions it does answer. This is the table that
    chooses ``CHARTGEN_CLARIFY_THRESHOLD``, rather than picking a round number
    and hoping. A threshold is worth raising only while accuracy-on-answered
    climbs faster than the ask rate.
    """
    pred, conf = _top1(probs)
    y = np.asarray(y_true, dtype=int)
    out: list[dict[str, Any]] = []
    for t in thresholds:
        answered = conf >= t
        n_ans = int(answered.sum())
        out.append(
            {
                "threshold": float(t),
                "answer_rate": float(np.mean(answered)),
                "clarify_rate": float(1.0 - np.mean(answered)),
                "accuracy_on_answered": (
                    float(np.mean(pred[answered] == y[answered])) if n_ans else float("nan")
                ),
                "n_answered": n_ans,
                # Accuracy the system would have had on the questions it declined,
                # had it guessed. Low is good: it means the threshold is
                # deferring on questions it would have got wrong.
                "accuracy_on_clarified": (
                    float(np.mean(pred[~answered] == y[~answered]))
                    if n_ans < len(y) else float("nan")
                ),
            }
        )
    return out

"""Multi-seed runs and the statistics for reporting them.

Two modes, and the distinction is deliberate:

``explore``  one seed. For scanning a space, finding candidates, catching bugs.
             Numbers from this mode are directions, not results.
``confirm``  five seeds, mean with a 95% confidence interval. The only mode whose
             numbers go in a write-up.

Why this matters here specifically: the dataset-leakage measurement found
contrastive accuracy varying by +/-0.155 across seeds on a template-disjoint
split, because which templates get held out dominates the score. A single-seed
comparison between two arms on that split is indistinguishable from noise. Any
conclusion of the form "the decoder arm beats the encoder arm" needs the paired
comparison in ``compare_paired``, not two single numbers.

The t-distribution critical values are tabulated rather than imported, so this
module needs only numpy. For n=5 (df=4) the value is 2.776, which is 42% wider
than the normal approximation's 1.96 -- using 1.96 at n=5 understates the
interval badly enough to change conclusions, which is why the table is here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

#: Two-sided 95% critical values of Student's t by degrees of freedom.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056,
    27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


def t_critical_95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T95:
        return _T95[df]
    return 1.96  # adequate beyond df=30


@dataclass
class Stat:
    """A metric summarised across seeds."""

    name: str
    values: list[float]
    mean: float
    #: Sample standard deviation (ddof=1), the right choice for a spread estimate.
    std: float
    sem: float
    ci95_lo: float
    ci95_hi: float
    min: float
    max: float
    n: int

    @property
    def half_width(self) -> float:
        return (self.ci95_hi - self.ci95_lo) / 2.0

    def format(self, places: int = 4) -> str:
        """``0.8213 +/- 0.0184`` -- mean and CI half-width, the reporting form."""
        if self.n <= 1:
            return f"{self.mean:.{places}f} (single seed, no interval)"
        return f"{self.mean:.{places}f} +/- {self.half_width:.{places}f}"

    def format_full(self, places: int = 4) -> str:
        if self.n <= 1:
            return f"{self.mean:.{places}f} (n=1)"
        return (
            f"{self.mean:.{places}f} +/- {self.half_width:.{places}f} "
            f"[{self.ci95_lo:.{places}f}, {self.ci95_hi:.{places}f}] "
            f"sd={self.std:.{places}f} n={self.n}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "n": self.n,
            "mean": self.mean, "std": self.std, "sem": self.sem,
            "ci95_lo": self.ci95_lo, "ci95_hi": self.ci95_hi,
            "min": self.min, "max": self.max,
            "values": self.values,
        }


def summarize_values(name: str, raw: Sequence[float]) -> Stat:
    vals = [float(v) for v in raw if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        nan = float("nan")
        return Stat(name, [], nan, nan, nan, nan, nan, nan, nan, 0)
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    if n == 1:
        return Stat(name, vals, mean, 0.0, 0.0, mean, mean, mean, mean, 1)
    std = float(arr.std(ddof=1))
    sem = std / math.sqrt(n)
    crit = t_critical_95(n - 1)
    return Stat(
        name=name, values=vals, mean=mean, std=std, sem=sem,
        ci95_lo=mean - crit * sem, ci95_hi=mean + crit * sem,
        min=float(arr.min()), max=float(arr.max()), n=n,
    )


@dataclass
class SeedAggregate:
    mode: str
    seeds: list[int]
    per_seed: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Stat] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)

    def get(self, metric: str) -> Stat:
        if metric not in self.stats:
            raise KeyError(f"no metric {metric!r}; have {sorted(self.stats)}")
        return self.stats[metric]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "seeds": self.seeds,
            "n_ok": len(self.per_seed),
            "n_failed": len(self.failures),
            "stats": {k: v.to_dict() for k, v in self.stats.items()},
            "per_seed": self.per_seed,
            "failures": self.failures,
        }

    def table(self, metrics: Sequence[str] | None = None, places: int = 4) -> str:
        names = list(metrics) if metrics else sorted(self.stats)
        width = max((len(n) for n in names), default=6)
        lines = [f"{'metric':<{width}}  {'mean +/- ci95':>24}  {'sd':>8}  {'min':>8}  {'max':>8}  n"]
        lines.append("-" * (width + 60))
        for name in names:
            if name not in self.stats:
                continue
            s = self.stats[name]
            lines.append(
                f"{name:<{width}}  {s.format(places):>24}  {s.std:8.4f}  "
                f"{s.min:8.4f}  {s.max:8.4f}  {s.n}"
            )
        return "\n".join(lines)


def run_seeds(
    fn: Callable[[int], dict[str, Any]],
    seeds: Sequence[int] = DEFAULT_SEEDS,
    mode: str | None = None,
    metrics: Sequence[str] | None = None,
    on_error: str = "record",
    progress: Callable[[str], None] | None = None,
) -> SeedAggregate:
    """Run ``fn(seed)`` for each seed and aggregate the numeric metrics it returns.

    ``fn`` returns a flat dict of metric name to number; non-numeric values are
    ignored rather than crashing, so a function can return diagnostics alongside
    metrics.

    ``on_error="record"`` keeps going and records the failure, so one bad seed
    does not discard four good ones. ``on_error="raise"`` is for development.
    A metric's ``n`` reflects only the seeds that succeeded, which is why ``n``
    is printed in the table rather than assumed to be ``len(seeds)``.
    """
    seeds = list(seeds)
    resolved_mode = mode or ("explore" if len(seeds) <= 1 else "confirm")
    agg = SeedAggregate(mode=resolved_mode, seeds=seeds)

    for seed in seeds:
        if progress:
            progress(f"seed {seed}")
        try:
            result = fn(seed)
        except Exception as exc:
            if on_error == "raise":
                raise
            agg.failures.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
            continue
        row = {"seed": seed, **result}
        agg.per_seed.append(row)

    keys = metrics
    if keys is None:
        found: list[str] = []
        for row in agg.per_seed:
            for k, v in row.items():
                if k != "seed" and isinstance(v, (int, float)) and not isinstance(v, bool):
                    if k not in found:
                        found.append(k)
        keys = found

    for key in keys:
        agg.stats[key] = summarize_values(
            key, [row.get(key) for row in agg.per_seed if key in row]
        )
    return agg


@dataclass
class PairedComparison:
    metric: str
    name_a: str
    name_b: str
    mean_a: float
    mean_b: float
    mean_diff: float
    ci95_lo: float
    ci95_hi: float
    n_pairs: int
    #: True when the interval for the difference excludes zero.
    significant: bool
    n_wins_a: int
    #: Seeds where B strictly beat A. NOT n_pairs - n_wins_a: that expression
    #: folds ties in with losses, which silently wrecks a sign test on any
    #: metric near ceiling. acc_contrastive_textual had the decoder at 0.9925,
    #: so most seeds were ties at 1.0; counting them as losses turned 9 wins
    #: against 1 real loss (p=0.021) into 9 against 16 (p=0.230) and reported a
    #: real effect as chance.
    n_losses_a: int = 0
    #: Seeds where the two were exactly equal.
    n_ties: int = 0

    def verdict(self) -> str:
        if self.n_pairs < 2:
            return f"{self.n_pairs} pair(s): no interval, no conclusion"
        direction = self.name_a if self.mean_diff > 0 else self.name_b
        if not self.significant:
            return (
                f"no detectable difference: {self.mean_diff:+.4f} "
                f"[{self.ci95_lo:+.4f}, {self.ci95_hi:+.4f}] spans zero over "
                f"{self.n_pairs} seeds"
            )
        return (
            f"{direction} is ahead by {abs(self.mean_diff):.4f} "
            f"[{min(abs(self.ci95_lo), abs(self.ci95_hi)):.4f}, "
            f"{max(abs(self.ci95_lo), abs(self.ci95_hi)):.4f}] over {self.n_pairs} seeds"
        )

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "verdict": self.verdict()}


def compare_paired(
    a: SeedAggregate,
    b: SeedAggregate,
    metric: str = "accuracy",
    name_a: str = "A",
    name_b: str = "B",
) -> PairedComparison:
    """Paired comparison of two arms over the same seeds.

    Pairing is what makes a close comparison decidable. Seed-to-seed variance on
    a template-disjoint split is large and *shared*: a seed that holds out hard
    templates is hard for every arm. Comparing marginal means throws that away
    and buries a real difference under common noise; differencing within a seed
    removes it.

    Only seeds present in both aggregates are used, and the pairing is by seed
    value rather than by position, so a failed seed in one arm cannot silently
    misalign the rest.
    """
    by_seed_a = {row["seed"]: row.get(metric) for row in a.per_seed if metric in row}
    by_seed_b = {row["seed"]: row.get(metric) for row in b.per_seed if metric in row}
    shared = sorted(set(by_seed_a) & set(by_seed_b))
    diffs = [float(by_seed_a[s]) - float(by_seed_b[s]) for s in shared]
    n = len(diffs)

    if n == 0:
        nan = float("nan")
        return PairedComparison(metric, name_a, name_b, nan, nan, nan, nan, nan, 0, False, 0)

    arr = np.asarray(diffs, dtype=np.float64)
    mean_diff = float(arr.mean())
    mean_a = float(np.mean([by_seed_a[s] for s in shared]))
    mean_b = float(np.mean([by_seed_b[s] for s in shared]))
    wins = int(np.sum(arr > 0))
    losses = int(np.sum(arr < 0))
    ties = int(np.sum(arr == 0))

    if n == 1:
        return PairedComparison(
            metric, name_a, name_b, mean_a, mean_b, mean_diff,
            float("nan"), float("nan"), 1, False, wins, losses, ties,
        )

    sd = float(arr.std(ddof=1))
    sem = sd / math.sqrt(n)
    crit = t_critical_95(n - 1)
    lo, hi = mean_diff - crit * sem, mean_diff + crit * sem
    return PairedComparison(
        metric=metric, name_a=name_a, name_b=name_b,
        mean_a=mean_a, mean_b=mean_b, mean_diff=mean_diff,
        ci95_lo=lo, ci95_hi=hi, n_pairs=n,
        significant=bool(lo > 0 or hi < 0),
        n_wins_a=wins, n_losses_a=losses, n_ties=ties,
    )

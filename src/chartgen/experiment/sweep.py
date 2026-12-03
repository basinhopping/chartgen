"""Sweep runner for overnight batches.

Built for the shared-node pattern: four tmux sessions, one per GPU, each running
a shard of the same sweep, all writing into one registry, all stopping at the
morning cutoff.

Three properties matter more than features here:

**Deadline-aware.** The cutoff is checked at run boundaries, and a run is not
started when the running average suggests it would overrun. A sweep stops clean
with every finished run already saved.

**Resumable.** Each configuration has a deterministic id. On restart, finished
configurations are skipped, so a sweep interrupted at the cutoff continues the
next night instead of starting over.

**Shardable.** ``shard=k, n_shards=4`` splits configurations deterministically by
id hash, so the four workers partition the grid with no coordination and no
shared state beyond the append-only index.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from chartgen.experiment.deadline import Deadline, DeadlineExceeded
from chartgen.experiment.registry import Registry, RunRecord, timed
from chartgen.experiment.seeds import DEFAULT_SEEDS, SeedAggregate, run_seeds


@dataclass(frozen=True)
class Config:
    """One point in the sweep grid."""

    values: tuple[tuple[str, Any], ...]

    @staticmethod
    def of(**kwargs) -> Config:
        return Config(tuple(sorted(kwargs.items())))

    def as_dict(self) -> dict[str, Any]:
        return dict(self.values)

    @property
    def id(self) -> str:
        blob = json.dumps(self.as_dict(), sort_keys=True, default=str).encode()
        return hashlib.blake2b(blob, digest_size=8).hexdigest()

    def label(self) -> str:
        return " ".join(f"{k}={v}" for k, v in self.values)


def grid(**axes: Sequence[Any]) -> list[Config]:
    """Cartesian product of named axes.

    ``grid(layer=[-1, 14], n_train=[50, 600])`` gives four configurations.
    Order is stable so shard assignment is reproducible across invocations.
    """
    keys = sorted(axes)
    combos = itertools.product(*(list(axes[k]) for k in keys))
    return [Config(tuple(zip(keys, combo))) for combo in combos]


@dataclass
class SweepResult:
    experiment: str
    results: dict[str, SeedAggregate] = field(default_factory=dict)
    configs: dict[str, Config] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    stopped_early: bool = False
    stop_reason: str = ""
    wall_seconds: float = 0.0

    def rows(self, metric: str = "accuracy") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cid, agg in self.results.items():
            if metric not in agg.stats:
                continue
            stat = agg.stats[metric]
            out.append(
                {
                    **self.configs[cid].as_dict(),
                    "config_id": cid,
                    "n_seeds": stat.n,
                    "mean": stat.mean,
                    "ci95_half": stat.half_width,
                    "std": stat.std,
                    "min": stat.min,
                    "max": stat.max,
                }
            )
        return sorted(out, key=lambda r: r["mean"], reverse=True)

    def best(self, metric: str = "accuracy") -> dict[str, Any] | None:
        rows = self.rows(metric)
        return rows[0] if rows else None

    def table(self, metric: str = "accuracy", top: int | None = None) -> str:
        rows = self.rows(metric)
        if not rows:
            return "(no results)"
        if top:
            rows = rows[:top]
        axis_keys = [k for k in rows[0] if k not in
                     {"config_id", "n_seeds", "mean", "ci95_half", "std", "min", "max"}]
        widths = {k: max(len(k), max(len(str(r[k])) for r in rows)) for k in axis_keys}
        header = "  ".join(f"{k:<{widths[k]}}" for k in axis_keys)
        lines = [f"{header}  {metric + ' (mean +/- ci95)':>26}  {'sd':>7}  n"]
        lines.append("-" * len(lines[0]))
        for r in rows:
            axes = "  ".join(f"{str(r[k]):<{widths[k]}}" for k in axis_keys)
            lines.append(
                f"{axes}  {r['mean']:>12.4f} +/- {r['ci95_half']:<9.4f}  "
                f"{r['std']:>7.4f}  {r['n_seeds']}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "wall_seconds": round(self.wall_seconds, 2),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "n_configs": len(self.results),
            "n_skipped": len(self.skipped),
            "configs": {cid: c.as_dict() for cid, c in self.configs.items()},
            "results": {cid: agg.to_dict() for cid, agg in self.results.items()},
        }


def _completed_config_ids(
    registry: Registry, experiment: str, corpus: str | None = None
) -> tuple[set[str], int]:
    """Config ids already completed FOR THIS CORPUS.

    Returns (done_ids, n_skipped_for_other_corpus).

    The corpus check is the point. ``Config.id`` hashes the config dict, which
    contains no information about the question corpus, so a config completed on
    one corpus looked identical to the same config on another. After adding 20
    templates, re-running a sweep would skip every configuration as "done",
    print "(no results)", exit 0 in eleven seconds, and leave the stale
    numbers in place looking current.

    Bumping the experiment name is a workaround for that and an unreliable one:
    it depends on remembering, and it silently fails if the config file on the
    machine running the sweep is older than the one you edited.

    A row whose corpus is unrecorded (written before the fingerprint existed) is
    NOT treated as done, because nothing can confirm which corpus produced it.
    That re-runs some old work, which is the right way for this to be wrong.
    """
    done: set[str] = set()
    other_corpus = 0
    for row in registry.list_runs(experiment):
        if row.get("status") != "ok":
            continue
        ids = [
            token.split("=", 1)[1]
            for token in (row.get("notes") or "").split()
            if token.startswith("config_id=")
        ]
        if not ids:
            continue
        if corpus is not None:
            row_corpus = (row.get("corpus") or "").strip()
            if row_corpus != corpus:
                other_corpus += len(ids)
                continue
        done.update(ids)
    return done, other_corpus


def run_sweep(
    experiment: str,
    configs: Iterable[Config],
    run_fn: Callable[..., dict[str, Any]],
    *,
    registry: Registry | None = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    deadline: Deadline | None = None,
    resume: bool = True,
    shard: int = 0,
    n_shards: int = 1,
    metrics: Sequence[str] | None = None,
    progress: Callable[[str], None] | None = print,
) -> SweepResult:
    """Run every configuration across every seed.

    ``run_fn(seed=..., **config)`` must return a flat dict of metrics. Each
    configuration's seeds are aggregated, and one registry record is written per
    configuration (not per seed), tagged with ``config_id=`` in notes so a resume
    can identify it.
    """
    configs = list(configs)
    if n_shards > 1:
        configs = [
            c for c in configs
            if int(hashlib.blake2b(c.id.encode(), digest_size=4).hexdigest(), 16) % n_shards == shard
        ]

    result = SweepResult(experiment=experiment)
    corpus_now: str | None = None
    try:
        from chartgen.router.datagen import corpus_fingerprint

        corpus_now = str(corpus_fingerprint()["corpus"])
    except Exception:
        corpus_now = None

    if registry and resume:
        done, other_corpus = _completed_config_ids(registry, experiment, corpus_now)
        if other_corpus and progress:
            progress(
                f"note: {other_corpus} completed run(s) of {experiment!r} are on a "
                f"different question corpus than the current {corpus_now}, so they "
                f"do NOT count as done and will be re-run. Their accuracies are "
                f"not comparable with the new ones."
            )
    else:
        done = set()
    started = time.perf_counter()
    durations: list[float] = []

    for i, config in enumerate(configs, start=1):
        if config.id in done:
            result.skipped.append(config.id)
            if progress:
                progress(f"[{i}/{len(configs)}] skip (done) {config.label()}")
            continue

        # Do not start a run that is likely to overrun the cutoff.
        if deadline is not None:
            if deadline.expired():
                result.stopped_early = True
                result.stop_reason = f"cutoff passed: {deadline.describe()}"
                if progress:
                    progress(f"STOP {result.stop_reason}")
                break
            if durations:
                estimate = sum(durations) / len(durations)
                if deadline.would_exceed(estimate):
                    result.stopped_early = True
                    result.stop_reason = (
                        f"next run (~{estimate:.0f}s) would overrun cutoff; "
                        f"{deadline.remaining_seconds():.0f}s left"
                    )
                    if progress:
                        progress(f"STOP {result.stop_reason}")
                    break

        if progress:
            remain = f" | {deadline.describe()}" if deadline else ""
            progress(f"[{i}/{len(configs)}] {config.label()}{remain}")

        t0 = time.perf_counter()
        record = RunRecord(
            experiment=experiment,
            config={**config.as_dict(), "seeds": list(seeds), "config_id": config.id},
            notes=f"config_id={config.id}",
        )
        try:
            with timed(record, registry):
                agg = run_seeds(
                    lambda s, c=config: run_fn(seed=s, **c.as_dict()),
                    seeds=seeds,
                    metrics=metrics,
                    on_error="record",
                )
                record.metrics = {
                    k: v.mean for k, v in agg.stats.items()
                }
                record.metrics["_stats"] = {k: v.to_dict() for k, v in agg.stats.items()}
                record.history = {"per_seed": agg.per_seed, "failures": agg.failures}
                result.results[config.id] = agg
                result.configs[config.id] = config
        except DeadlineExceeded as exc:
            result.stopped_early = True
            result.stop_reason = str(exc)
            if progress:
                progress(f"STOP {exc}")
            break
        except Exception as exc:  # recorded by `timed`, then kept going
            if progress:
                progress(f"  FAILED {type(exc).__name__}: {exc}")
            continue
        durations.append(time.perf_counter() - t0)

    result.wall_seconds = time.perf_counter() - started
    return result


def load_sweep_config(path: str | Path) -> dict[str, Any]:
    """Load a sweep definition from YAML.

    Shape::

        experiment: layer_sweep
        seeds: [0, 1, 2, 3, 4]
        fixed:
          split: template_disjoint
          arm: decoder
        axes:
          layer: [0, 7, 14, 21, 28, mean]
          n_train: [50, 100, 250, 500, 600]
    """
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if "experiment" not in data:
        raise ValueError(f"{path}: sweep config needs an 'experiment' name")
    data.setdefault("seeds", list(DEFAULT_SEEDS))
    data.setdefault("fixed", {})
    data.setdefault("axes", {})
    if not data["axes"]:
        raise ValueError(f"{path}: sweep config needs at least one axis")
    return data


def configs_from_yaml(path: str | Path) -> tuple[str, list[Config], list[int], dict[str, Any]]:
    data = load_sweep_config(path)
    fixed = data["fixed"]
    axes = {k: list(v) for k, v in data["axes"].items()}
    configs = [Config.of(**{**fixed, **c.as_dict()}) for c in grid(**axes)]
    return data["experiment"], configs, list(data["seeds"]), fixed

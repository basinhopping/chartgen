"""Results documents.

One document per run, in a fixed order that answers the questions an advisor asks
first, in the order they ask them:

    1. Findings summary        what came out of it
    2. What was done           the configuration, enough to reproduce
    3. How I found this        the process, because "how did you get this" is
                               always the first question
    4. Full detail             tables, confusion matrices, calibration
    5. Comparison with best    this run against the previous best, not a changelog
    6. Run time

The ordering is the point. A document that opens with methodology makes the
reader hunt for the result, and a rolling changelog makes them reconstruct the
history themselves. Findings first, one document per run, nothing overwritten.

``diff_against_best`` is what makes section 5 a comparison rather than a
restatement: it pulls the previous best for the same experiment out of the
registry and states the delta with its interval, so "better" is a claim with a
number attached.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from chartgen.experiment.registry import Registry
from chartgen.experiment.seeds import SeedAggregate, Stat, compare_paired


def _fmt_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 90:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(seconds), 60)
    if minutes < 90:
        return f"{minutes}m{rest:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _stat_row(name: str, stat: Stat, places: int = 4) -> str:
    if stat.n == 0:
        return f"| {name} | - | - | - | 0 |"
    if stat.n == 1:
        return f"| {name} | {stat.mean:.{places}f} | n/a | n/a | 1 |"
    return (
        f"| {name} | {stat.mean:.{places}f} | +/- {stat.half_width:.{places}f} "
        f"| {stat.min:.{places}f} - {stat.max:.{places}f} | {stat.n} |"
    )


def metrics_table(
    agg: SeedAggregate,
    metrics: Sequence[str] = (
        "accuracy", "macro_f1", "acc_easy", "acc_contrastive",
        "ece_uniform", "brier", "temperature",
    ),
) -> str:
    lines = [
        "| metric | mean | 95% CI | range | seeds |",
        "|---|---|---|---|---|",
    ]
    for name in metrics:
        if name in agg.stats:
            lines.append(_stat_row(name, agg.stats[name]))
    return "\n".join(lines)


def confusion_table(confusion: list[list[int]], labels: Sequence[str]) -> str:
    header = "| true \\ pred | " + " | ".join(labels) + " | recall |"
    sep = "|---" * (len(labels) + 2) + "|"
    lines = [header, sep]
    for i, name in enumerate(labels):
        row = confusion[i]
        total = sum(row)
        recall = row[i] / total if total else float("nan")
        lines.append(
            f"| **{name}** | " + " | ".join(str(v) for v in row) + f" | {recall:.3f} |"
        )
    precisions = []
    for j in range(len(labels)):
        col = sum(confusion[i][j] for i in range(len(labels)))
        precisions.append(f"{confusion[j][j] / col:.3f}" if col else "-")
    lines.append("| **precision** | " + " | ".join(precisions) + " | |")
    return "\n".join(lines)


def diff_against_best(
    registry: Registry,
    experiment: str,
    agg: SeedAggregate,
    metric: str = "accuracy",
    exclude_run_id: str | None = None,
) -> str:
    """Compare this run with the best previous run of the same experiment."""
    rows = [
        r for r in registry.list_runs(experiment)
        if r.get("status") == "ok"
        and r.get(metric) not in (None, "")
        and r.get("run_id") != exclude_run_id
    ]
    if not rows:
        return (
            "No previous run of this experiment, so there is nothing to compare "
            "against. This run is the baseline that later runs are measured from."
        )

    def value(row: dict[str, Any]) -> float:
        try:
            return float(row[metric])
        except (TypeError, ValueError):
            return float("-inf")

    best = max(rows, key=value)
    previous = value(best)
    if previous == float("-inf"):
        return "No previous run recorded a comparable metric."

    current = agg.stats[metric].mean if metric in agg.stats else float("nan")
    delta = current - previous
    direction = "beats" if delta > 0 else ("matches" if abs(delta) < 1e-9 else "trails")

    lines = [
        f"Previous best {metric} for `{experiment}`: **{previous:.4f}** "
        f"(run `{best['run_id']}`, {best.get('started_at', 'unknown date')}).",
        "",
        f"This run: **{current:.4f}**, which {direction} it by "
        f"**{abs(delta):.4f}**.",
    ]

    stat = agg.stats.get(metric)
    if stat is not None and stat.n > 1:
        if stat.ci95_lo > previous:
            lines.append(
                f"\nThe 95% interval for this run [{stat.ci95_lo:.4f}, "
                f"{stat.ci95_hi:.4f}] lies entirely above the previous best, so "
                f"the improvement is larger than seed noise."
            )
        elif stat.ci95_hi < previous:
            lines.append(
                f"\nThe 95% interval [{stat.ci95_lo:.4f}, {stat.ci95_hi:.4f}] lies "
                f"entirely below the previous best: this is a genuine regression, "
                f"not noise."
            )
        else:
            lines.append(
                f"\nThe 95% interval [{stat.ci95_lo:.4f}, {stat.ci95_hi:.4f}] "
                f"contains the previous best, so this difference is **not** "
                f"distinguishable from seed variation. Treat the two as tied. A "
                f"paired comparison over shared seeds would be needed to call it."
            )
    else:
        lines.append(
            "\nSingle seed, so no interval and no claim about whether this "
            "difference is real. Re-run with five seeds before reporting it."
        )
    return "\n".join(lines)


def write_results_doc(
    path: str | Path,
    *,
    title: str,
    experiment: str,
    agg: SeedAggregate,
    findings: Sequence[str],
    what_was_done: str,
    how_i_found_this: str,
    registry: Registry | None = None,
    detail_sections: dict[str, str] | None = None,
    run_time_seconds: float | None = None,
    limitations: Sequence[str] = (),
    next_steps: Sequence[str] = (),
    reproduce_command: str = "",
    exclude_run_id: str | None = None,
) -> Path:
    """Render a results document and write it to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    total = run_time_seconds
    if total is None:
        stat = agg.stats.get("wall_seconds")
        total = (stat.mean * stat.n) if stat else 0.0

    parts: list[str] = [f"# {title}", ""]
    parts.append(f"**Date:** {now}  ")
    parts.append(f"**Experiment:** `{experiment}`  ")
    parts.append(f"**Seeds:** {agg.seeds} ({agg.mode} mode)  ")
    parts.append(f"**Total run time:** {_fmt_seconds(total)}")
    if reproduce_command:
        parts.append(f"\n**Reproduce:** `{reproduce_command}`")
    parts.append("")

    # 1 -----------------------------------------------------------------
    parts.append("## Findings summary")
    parts.append("")
    for item in findings:
        parts.append(f"- {item}")
    parts.append("")
    parts.append(metrics_table(agg))
    parts.append("")
    if agg.mode == "explore":
        parts.append(
            "> Single-seed exploratory run. These numbers are directions, not "
            "results, and are not for the write-up."
        )
        parts.append("")

    # 2 -----------------------------------------------------------------
    parts.append("## What was done")
    parts.append("")
    parts.append(what_was_done.strip())
    parts.append("")

    # 3 -----------------------------------------------------------------
    parts.append("## How I found this")
    parts.append("")
    parts.append(how_i_found_this.strip())
    parts.append("")

    # 4 -----------------------------------------------------------------
    parts.append("## Full detail")
    parts.append("")
    if agg.failures:
        parts.append(f"**{len(agg.failures)} seed(s) failed** and are excluded:")
        parts.append("")
        for failure in agg.failures:
            parts.append(f"- seed {failure['seed']}: `{failure['error']}`")
        parts.append("")
    parts.append("### Per-seed results")
    parts.append("")
    keys = [
        k for k in ("seed", "accuracy", "macro_f1", "acc_easy", "acc_contrastive",
                    "ece_uniform", "temperature", "n_train", "epochs_run")
        if any(k in row for row in agg.per_seed)
    ]
    parts.append("| " + " | ".join(keys) + " |")
    parts.append("|" + "---|" * len(keys))
    for row in agg.per_seed:
        cells = []
        for k in keys:
            v = row.get(k, "")
            cells.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        parts.append("| " + " | ".join(cells) + " |")
    parts.append("")
    for heading, body in (detail_sections or {}).items():
        parts.append(f"### {heading}")
        parts.append("")
        parts.append(body.strip())
        parts.append("")

    # 5 -----------------------------------------------------------------
    parts.append("## Comparison with previous best")
    parts.append("")
    if registry is not None:
        parts.append(
            diff_against_best(registry, experiment, agg, exclude_run_id=exclude_run_id)
        )
    else:
        parts.append("No registry supplied, so no comparison was made.")
    parts.append("")

    if limitations:
        parts.append("## Limitations")
        parts.append("")
        for item in limitations:
            parts.append(f"- {item}")
        parts.append("")

    if next_steps:
        parts.append("## Next")
        parts.append("")
        for item in next_steps:
            parts.append(f"- {item}")
        parts.append("")

    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def weekly_summary(
    path: str | Path,
    registry: Registry,
    *,
    since: str,
    title: str = "Weekly summary",
    experiments: Sequence[str] | None = None,
) -> Path:
    """Roll up every run since a date, one large header per experiment.

    Each experiment gets its own section so it is obvious at a glance which block
    holds which result, rather than numbers scattered through prose.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r for r in registry.list_runs() if (r.get("started_at") or "") >= since]
    if experiments:
        rows = [r for r in rows if r.get("experiment") in experiments]

    by_experiment: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_experiment.setdefault(row.get("experiment", "unknown"), []).append(row)

    parts = [
        f"# {title}",
        "",
        f"**Window:** since {since}  ",
        f"**Runs:** {len(rows)} across {len(by_experiment)} experiment(s)",
        "",
    ]
    if not rows:
        parts.append("No runs in this window.")
        path.write_text("\n".join(parts), encoding="utf-8")
        return path

    for experiment in sorted(by_experiment):
        group = by_experiment[experiment]
        ok = [r for r in group if r.get("status") == "ok"]
        parts.append(f"# {experiment}")
        parts.append("")
        parts.append(f"{len(group)} run(s), {len(ok)} successful.")
        parts.append("")

        def acc(row: dict[str, Any]) -> float:
            try:
                return float(row.get("accuracy") or "-inf")
            except ValueError:
                return float("-inf")

        if ok:
            best = max(ok, key=acc)
            parts.append(
                f"**Best:** accuracy {best.get('accuracy')} "
                f"(arm `{best.get('arm')}`, layer `{best.get('layer')}`, "
                f"split `{best.get('split')}`, run `{best.get('run_id')}`)"
            )
            parts.append("")
        cols = ["run_id", "arm", "layer", "n_train", "accuracy",
                "acc_contrastive", "ece", "status", "duration_s"]
        parts.append("| " + " | ".join(cols) + " |")
        parts.append("|" + "---|" * len(cols))
        for row in sorted(group, key=acc, reverse=True):
            parts.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
        parts.append("")

    path.write_text("\n".join(parts), encoding="utf-8")
    return path

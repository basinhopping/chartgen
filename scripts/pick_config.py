#!/usr/bin/env python
"""Choose a LoRA configuration from DEV reports, and print its flags.

    python scripts/pick_config.py artifacts/handwritten/dev-grid
    python scripts/pick_config.py artifacts/handwritten/dev-grid --print flags

WHY A SCRIPT AND NOT A JUDGEMENT CALL. The 2026-11-18 grid picked the best of
six configurations on the same 150 questions it reported, so its headline
(+0.0496, p=0.035) was a maximum over six correlated tests and did not survive
a correction for them. That is findings/008's mistake one level up: selecting
and reporting on the same data.

The fix has two halves. The dev/test split of the hand-written set is one. This
is the other: selection has to be a rule written down before the numbers are
seen, applied mechanically, so it cannot drift toward whichever configuration
happens to look best on the half being reported.

THE RULE, fixed in advance:

  1. Consider only reports scored on the DEV half. A report on 'test' or 'all'
     is refused, because selecting on either defeats the purpose.
  2. Rank by accuracy on the FREE questions, which is the quantity the project
     cares about. Frame accuracy has been near ceiling since findings/002 and
     ranking on it would choose a configuration good at the thing that was
     never hard.
  3. Break ties, within 0.005, by the worst per-cell accuracy. A configuration
     that is even across route classes is preferable to one that wins on
     average by collapsing a class, which is what the 2026-11-18 grid did:
     textual rose 0.38 while numeric and hybrid fell 0.115.
  4. Break remaining ties by the smaller rank, since the cheaper model is
     preferable when nothing separates them.

Exits non-zero if no usable dev report is found, so a driver stops rather than
silently falling back to a default configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TIE_BAND = 0.005


def load_dev_reports(directory: Path) -> tuple[list[dict], list[str]]:
    """Every report in ``directory`` scored on the dev half, plus skip reasons."""
    rows: list[dict] = []
    skipped: list[str] = []
    for path in sorted(directory.glob("*.json")):
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            skipped.append(f"{path.name}: unreadable ({exc})")
            continue
        split = d.get("handwritten_split")
        if split != "dev":
            skipped.append(
                f"{path.name}: scored on {split!r}, not 'dev'"
            )
            continue
        for key, summary in d.get("summaries", {}).items():
            if key == "tfidf":
                continue
            byph = summary.get("by_phrasing", {})
            free = byph.get("free", {}).get("accuracy", {}).get("mean")
            if free is None:
                skipped.append(f"{path.name}:{key}: no free accuracy")
                continue
            cells = summary.get("cells", {})
            free_cells = [
                v.get("accuracy_mean") for k, v in cells.items()
                if k.endswith("/free") and v.get("accuracy_mean") is not None
            ]
            args_ = d.get("args", {}) or {}
            rows.append({
                "file": path.name,
                "arm": summary.get("arm", key),
                "free": float(free),
                "worst_free_cell": min(free_cells) if free_cells else float("nan"),
                "rank": args_.get("ft_rank"),
                "lr": args_.get("ft_lr"),
                "mode": args_.get("ft_mode"),
                "model": args_.get("ft_model") or args_.get("model"),
                "epochs": args_.get("ft_epochs"),
                "seeds": summary.get("n_seeds"),
            })
    return rows, skipped


def choose(rows: list[dict]) -> dict:
    """Apply the fixed rule. Raises ValueError if there is nothing to choose."""
    if not rows:
        raise ValueError("no usable dev reports")
    best_free = max(r["free"] for r in rows)
    contenders = [r for r in rows if r["free"] >= best_free - TIE_BAND]
    # Within the tie band: evenest across cells first, then smaller rank.
    contenders.sort(
        key=lambda r: (
            -(r["worst_free_cell"] if r["worst_free_cell"] == r["worst_free_cell"]
              else -1.0),
            r["rank"] if isinstance(r["rank"], (int, float)) else 1e9,
        )
    )
    return contenders[0]


def flags_for(row: dict) -> str:
    """The probe flags that reproduce this configuration."""
    parts = []
    if row.get("model"):
        parts += ["--ft-model", str(row["model"])]
    if row.get("mode"):
        parts += ["--ft-mode", str(row["mode"])]
    if row.get("rank") is not None:
        parts += ["--ft-rank", str(row["rank"])]
    if row.get("lr") is not None:
        parts += ["--ft-lr", str(row["lr"])]
    if row.get("epochs") is not None:
        parts += ["--ft-epochs", str(row["epochs"])]
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("directory", help="directory of dev-half report JSONs")
    ap.add_argument("--print", dest="what", default="table",
                    choices=["table", "flags", "json"],
                    help="'flags' prints only the probe flags, for a driver to "
                         "interpolate into a command")
    args = ap.parse_args(argv)

    directory = Path(args.directory)
    if not directory.is_dir():
        print(f"not a directory: {directory}", file=sys.stderr)
        return 2

    rows, skipped = load_dev_reports(directory)
    if not rows:
        print(f"no usable dev reports in {directory}", file=sys.stderr)
        for s in skipped:
            print(f"  skipped {s}", file=sys.stderr)
        return 3

    try:
        winner = choose(rows)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 3

    if args.what == "flags":
        print(flags_for(winner))
        return 0
    if args.what == "json":
        print(json.dumps({"winner": winner, "considered": rows,
                          "skipped": skipped}, indent=2))
        return 0

    print(f"\n{len(rows)} configuration(s) on the DEV half in {directory}")
    if skipped:
        print(f"{len(skipped)} file(s) skipped:")
        for s in skipped:
            print(f"    {s}")
    print()
    hdr = (f"  {'free':>8}  {'worst cell':>11}  {'rank':>5}  {'lr':>8}  "
           f"{'seeds':>6}  arm")
    print(hdr)
    print("  " + "-" * (len(hdr) + 20))
    for r in sorted(rows, key=lambda r: -r["free"]):
        mark = "  <--" if r is winner else ""
        print(f"  {r['free']:>8.4f}  {r['worst_free_cell']:>11.4f}  "
              f"{str(r['rank']):>5}  {str(r['lr']):>8}  {str(r['seeds']):>6}  "
              f"{str(r['arm'])[:38]}{mark}")
    print()
    print(f"chosen by the fixed rule: {flags_for(winner)}")
    print("  selected on DEV only. Evaluate it once on TEST and report that.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

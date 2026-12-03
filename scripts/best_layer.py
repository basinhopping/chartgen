#!/usr/bin/env python
"""Read a layer-sweep report and print the layer to use, by a fixed rule.

    python scripts/best_layer.py artifacts/handwritten/scale-Qwen2.5-3B-dev.json

WHY A RULE AND NOT A LOOK. A layer sweep over 29 layers is 29 correlated tests,
and taking its maximum on the half being reported is how findings/008 produced
a +0.158 that collapsed to +0.020 once the layer was chosen on separate data.
So the sweep runs on the dev half, this prints the winner, and the test half is
scored once at that layer.

THE RULE: highest WORST per-cell accuracy on the free questions. Not the mean.
A layer that wins on average by collapsing one route class is not the layer to
ship, and that failure is real in this project: the 2026-11-18 LoRA grid gained
0.38 on textual while losing 0.115 across numeric and hybrid. Ties go to the
earlier layer, since a shallower read is cheaper and, on a decoder, less likely
to be reading next-token features.

Refuses a report scored on 'test', because selecting there is the thing this
exists to prevent. Exits non-zero when it cannot choose, so a driver skips the
stage rather than silently falling back to a default layer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_LAYER_RE = re.compile(r"L(-?\d+|mean)")


def layer_rows(report: dict) -> list[dict]:
    """One row per swept layer: its label, worst free cell, and mean free."""
    rows: list[dict] = []
    for key, summary in (report.get("summaries") or {}).items():
        if key == "tfidf":
            continue
        hay = f"{key} {summary.get('arm', '')}"
        m = _LAYER_RE.search(hay)
        if not m:
            continue
        cells = [
            v.get("accuracy_mean")
            for k, v in (summary.get("cells") or {}).items()
            if k.endswith("/free") and v.get("accuracy_mean") is not None
        ]
        if not cells:
            continue
        free = (summary.get("by_phrasing", {}).get("free", {})
                .get("accuracy", {}).get("mean"))
        rows.append({
            "layer": m.group(1),
            "worst_free_cell": min(cells),
            "free": free,
            "key": key,
        })
    return rows


def _sort_key(row: dict) -> tuple:
    # "mean" sorts last among ties: an averaged read is harder to justify in a
    # write-up than a specific layer that does as well.
    layer = row["layer"]
    numeric = int(layer) if layer != "mean" else 10_000
    return (-row["worst_free_cell"], numeric)


def choose(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no layers with per-cell accuracies in this report")
    return sorted(rows, key=_sort_key)[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("report")
    ap.add_argument("--allow-split", default="dev",
                    help="which handwritten_split the report must have; "
                         "'any' disables the check")
    ap.add_argument("--table", action="store_true",
                    help="print every layer instead of just the winner")
    args = ap.parse_args(argv)

    path = Path(args.report)
    if not path.is_file():
        print(f"no such report: {path}", file=sys.stderr)
        return 2
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2

    split = report.get("handwritten_split")
    if args.allow_split != "any" and split != args.allow_split:
        print(f"{path.name} is scored on {split!r}, not {args.allow_split!r}; "
              f"choosing a layer there would be selection on the reported half",
              file=sys.stderr)
        return 3

    rows = layer_rows(report)
    try:
        winner = choose(rows)
    except ValueError as exc:
        print(f"{path.name}: {exc}", file=sys.stderr)
        return 3

    if args.table:
        print(f"\n{len(rows)} layers in {path.name} (scored on {split})")
        print(f"  {'layer':>7}  {'worst free cell':>16}  {'free mean':>10}")
        print("  " + "-" * 38)
        for r in sorted(rows, key=_sort_key):
            mark = "  <--" if r is winner else ""
            free = f"{r['free']:.4f}" if isinstance(r["free"], float) else "-"
            print(f"  {r['layer']:>7}  {r['worst_free_cell']:>16.4f}  "
                  f"{free:>10}{mark}")
        print(f"\nchosen: layer {winner['layer']} "
              f"(best worst-cell {winner['worst_free_cell']:.4f})")
        return 0

    print(winner["layer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

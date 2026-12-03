"""Rebuild artifacts/runs/index.csv from the per-run record.json files.

Needed after a change to RunRecord.index_row: the CSV is written once, at run
time, so a reader fix does not retroactively populate columns that were blank.
Every number is already in the records; this only re-derives the flat index.

    python scripts/reindex.py [artifacts/runs]

The existing index is moved aside rather than overwritten, because an
append-only run log is not something to clobber on the strength of a script.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from chartgen.experiment.registry import INDEX_COLUMNS, RunRecord


def main(argv: list[str]) -> int:
    # argparse with --runs, matching scripts/compare.py. This used to read a
    # bare argv[1], so `reindex.py --runs artifacts/runs` took "--runs" as the
    # directory and failed with "no such directory: --runs" -- a confusing error
    # for a correct-looking command, given the sibling script wants the flag.
    # The positional form still works so older notes keep running.
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_positional", nargs="?", default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--runs", default=None,
                    help="run registry directory (default: artifacts/runs)")
    args = ap.parse_args(argv[1:])

    if args.runs and args.runs_positional and args.runs != args.runs_positional:
        print(f"given two different run directories: "
              f"{args.runs_positional!r} and --runs {args.runs!r}")
        return 1

    root = Path(args.runs or args.runs_positional or "artifacts/runs")
    if not root.is_dir():
        print(f"no such directory: {root}")
        return 1

    records = sorted(root.glob("*/record.json"))
    if not records:
        print(f"no record.json files under {root}")
        return 1

    rows = []
    for path in records:
        data = json.loads(path.read_text(encoding="utf-8"))
        record = RunRecord(
            experiment=data.get("experiment", "unknown"),
            config=data.get("config") or {},
            run_id=data.get("run_id") or path.parent.name,
            started_at=data.get("started_at", ""),
            finished_at=data.get("finished_at", ""),
            duration_s=float(data.get("duration_s") or 0.0),
            status=data.get("status", "unknown"),
            metrics=data.get("metrics") or {},
            notes=data.get("notes", ""),
            environment=data.get("environment") or {},
        )
        rows.append(record.index_row())

    rows.sort(key=lambda r: r.get("started_at") or "")
    index = root / "index.csv"
    if index.is_file():
        backup = root / "index.csv.bak"
        shutil.copy2(index, backup)
        print(f"previous index backed up to {backup}")

    with index.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in INDEX_COLUMNS})

    filled = sum(1 for r in rows if r.get("acc_contrastive") not in ("", None))
    print(f"reindexed {len(rows)} run(s) -> {index}")
    print(f"  acc_contrastive populated for {filled}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

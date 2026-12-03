"""Run records: the atlas.

Every run, exploratory or final, writes an immutable record. One directory per
run holding the full config, metrics, training history and environment, plus one
append-only index row for cross-run comparison.

The requirement this satisfies is specific: an advisor should be able to ask "what
did you try, and what did each setting give you" and get an answer from the
artifacts rather than from memory. That means the record has to capture the
config *as run* (not as intended), the metrics, and enough environment to explain
a number that will not reproduce. A rolling changelog does not survive that
question; one file per run does.

Nothing here deletes or rewrites a record. A bad run is annotated via `status`,
never removed, because "why is there a gap in the sweep" is a question with no
good answer.
"""

from __future__ import annotations

import csv
import getpass
import json
import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: Columns in the flat index. Appended to, never reordered, so an older index
#: stays readable. Unknown columns in an older file are backfilled empty.
INDEX_COLUMNS = [
    "run_id", "started_at", "finished_at", "duration_s", "status",
    "experiment", "arm", "layer", "split", "n_train", "seed",
    "accuracy", "macro_f1", "acc_easy", "acc_contrastive",
    "ece", "temperature", "notes",
    # Appended 2026-11-02. `pooling` was an axis of pooling_sweep that never
    # reached the index, so three rows differing only by pooling were
    # indistinguishable here. `corpus` and `n_templates` identify the question
    # corpus: accuracy from two different corpora is not comparable, and
    # nothing else in a row says which one produced it.
    "pooling", "corpus", "n_templates",
]


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            dirty = subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        pass
    return "unknown"


def environment_snapshot() -> dict[str, Any]:
    """Enough to explain a number that will not reproduce."""
    snap: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "user": getpass.getuser() if hasattr(getpass, "getuser") else "unknown",
        "git_commit": _git_commit(),
        "cwd": os.getcwd(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import numpy
        snap["numpy"] = numpy.__version__
    except ImportError:
        pass
    try:
        import sklearn
        snap["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    try:
        import torch
        snap["torch"] = torch.__version__
        snap["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snap["gpu_name"] = torch.cuda.get_device_name(0)
            snap["gpu_count"] = torch.cuda.device_count()
            snap["cuda_version"] = torch.version.cuda
    except ImportError:
        snap["torch"] = None
    try:
        import transformers
        snap["transformers"] = transformers.__version__
    except ImportError:
        pass
    try:
        # Which dtype keyword this transformers wants. Recorded because a
        # library rename that silently loads a model in float32 instead of
        # bfloat16 changes timings and memory without changing any config, and
        # this is the field that explains it afterwards.
        from chartgen.compat import dtype_kwarg
        snap["transformers_dtype_kwarg"] = dtype_kwarg()
    except Exception:
        pass
    try:
        # Which question corpus produced this number. Without it, adding a
        # single template makes every earlier record incomparable with every
        # later one while the rows go on sitting in the same table looking like
        # a sequence of results. scripts/compare.py refuses to pair rows whose
        # `corpus` differs.
        from chartgen.router.datagen import corpus_fingerprint
        snap["corpus"] = corpus_fingerprint()
    except Exception:
        pass
    return snap


@dataclass
class RunRecord:
    experiment: str
    config: dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    started_at: str = ""
    finished_at: str = ""
    duration_s: float = 0.0
    status: str = "running"
    metrics: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    #: Free-form extras: confusion matrices, threshold tables, per-item predictions.
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id:
            # Time-ordered prefix so `ls` sorts chronologically, plus a short
            # random suffix so four concurrent GPU workers cannot collide.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            self.run_id = f"{stamp}-{self.experiment}-{uuid.uuid4().hex[:6]}"
        if not self.started_at:
            self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not self.environment:
            self.environment = environment_snapshot()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment": self.experiment,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": round(self.duration_s, 3),
            "notes": self.notes,
            "config": self.config,
            "metrics": self.metrics,
            "history": self.history,
            "environment": self.environment,
            "extra": self.extra,
        }

    def index_row(self) -> dict[str, Any]:
        m, c = self.metrics, self.config
        subsets = m.get("subsets") or {}

        def sub(name: str) -> Any:
            """Subset accuracy, from either metrics shape.

            A single run reports subsets nested (``metrics["subsets"]["easy"]
            ["accuracy"]``) because that is what ``classify_report`` produces.
            A sweep reports them flat (``metrics["acc_easy"]``) because
            ``run_seeds`` aggregates flat numeric keys and cannot aggregate a
            nested dict. Reading only the nested shape left acc_easy and
            acc_contrastive empty for every swept run -- so the contrastive
            number, which is the one worth reporting, was missing from exactly
            the table anyone would look at. Both shapes are now accepted.
            """
            flat = m.get(f"acc_{name}")
            if isinstance(flat, (int, float)):
                return flat
            entry = subsets.get(name) or {}
            return entry.get("accuracy", "")

        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": round(self.duration_s, 3),
            "status": self.status,
            "experiment": self.experiment,
            "arm": c.get("arm", ""),
            "layer": c.get("layer", ""),
            "split": c.get("split", ""),
            "n_train": c.get("n_train", ""),
            "seed": c.get("seed", ""),
            "accuracy": m.get("accuracy", ""),
            "macro_f1": m.get("macro_f1", ""),
            "acc_easy": sub("easy"),
            "acc_contrastive": sub("contrastive"),
            "ece": m.get("ece_uniform", m.get("ece", "")),
            "temperature": m.get("temperature", ""),
            "notes": self.notes,
            "pooling": c.get("pooling", ""),
            # Read from the environment snapshot rather than the config: the
            # corpus is not something a run chooses, it is something a run is
            # subject to, and recording it from the config would let a stale
            # config claim a corpus it did not use.
            "corpus": (self.environment.get("corpus") or {}).get("corpus", ""),
            "n_templates": (self.environment.get("corpus") or {}).get("n_templates", ""),
        }


class Registry:
    """Filesystem-backed run store at ``<artifact_dir>/runs``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.csv"

    # ------------------------------------------------------------------ write
    def save(self, record: RunRecord) -> Path:
        run_dir = self.root / record.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "record.json"
        path.write_text(
            json.dumps(record.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        self._append_index(record)
        return path

    def _append_index(self, record: RunRecord) -> None:
        row = record.index_row()
        exists = self.index_path.is_file()
        # Append-only, and the header is written once. Four GPU workers append to
        # this file concurrently; one short line per run keeps the write atomic
        # enough in practice on a local filesystem.
        with self.index_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in INDEX_COLUMNS})

    def attach(self, record: RunRecord, name: str, payload: Any) -> Path:
        """Write a side artifact (predictions, figure data) next to the record."""
        run_dir = self.root / record.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / name
        if isinstance(payload, (dict, list)):
            path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        elif isinstance(payload, (str, bytes)):
            mode = "wb" if isinstance(payload, bytes) else "w"
            with path.open(mode) as fh:
                fh.write(payload)
        else:
            path.write_text(str(payload), encoding="utf-8")
        return path

    # ------------------------------------------------------------------- read
    def load(self, run_id: str) -> dict[str, Any]:
        return json.loads((self.root / run_id / "record.json").read_text(encoding="utf-8"))

    def list_runs(self, experiment: str | None = None) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        with self.index_path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if experiment:
            rows = [r for r in rows if r.get("experiment") == experiment]
        return rows

    def dataframe(self):
        """The index as a pandas DataFrame, for notebooks."""
        import pandas as pd

        if not self.index_path.is_file():
            return pd.DataFrame(columns=INDEX_COLUMNS)
        return pd.read_csv(self.index_path)


class timed:
    """Context manager stamping a record's timing and status.

    A failing run is still saved, with ``status="failed"`` and the traceback in
    notes, because a sweep with silent gaps is worse than one with recorded
    failures.
    """

    def __init__(self, record: RunRecord, registry: Registry | None = None):
        self.record = record
        self.registry = registry
        self._t0 = 0.0

    def __enter__(self) -> RunRecord:
        self._t0 = time.perf_counter()
        self.record.status = "running"
        return self.record

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.record.duration_s = time.perf_counter() - self._t0
        self.record.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if exc_type is None:
            self.record.status = "ok"
        else:
            self.record.status = "failed"
            self.record.notes = (
                f"{self.record.notes} | {exc_type.__name__}: {exc}".strip(" |")
            )[:500]
        if self.registry is not None:
            self.registry.save(self.record)
        return False  # never swallow the exception

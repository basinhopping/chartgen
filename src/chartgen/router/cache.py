"""On-disk cache for feature banks.

The economics of this project rest on this file. Computing hidden states for 600
questions through a 1.5B decoder is the only expensive step in the router
experiment; everything after it is a linear model over a few hundred cached
vectors. Cache that step once and the entire sweep -- 29 layers x 5 training-set
sizes x 5 seeds x 4 arms -- costs one GPU pass in total instead of several
hundred.

The cache key covers everything that changes the features: model name, pooling,
max length, normalisation, dtype, and a hash of the exact question list in order.
Getting this key wrong is the one way this file can cause a silent wrong result,
so the question hash is included rather than just a count: a cache built for seed
0's dataset must not be served to seed 1's, and a count check would not catch
that.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chartgen.router.arms import FeatureBank

CACHE_VERSION = 1


def questions_fingerprint(questions: list[str]) -> str:
    """Order-sensitive hash of the exact question list."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(len(questions)).encode())
    for q in questions:
        h.update(b"\x00")
        h.update(q.encode("utf-8"))
    return h.hexdigest()


def _config_fingerprint(extractor: Any) -> dict[str, Any]:
    cfg = getattr(extractor, "config", None)
    if cfg is None:
        return {"extractor": getattr(extractor, "name", type(extractor).__name__)}
    raw = asdict(cfg) if is_dataclass(cfg) else dict(vars(cfg))
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(raw.items())}


def cache_key(extractor: Any, questions: list[str]) -> str:
    payload = {
        "version": CACHE_VERSION,
        "extractor_class": type(extractor).__name__,
        "config": _config_fingerprint(extractor),
        "questions": questions_fingerprint(questions),
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.blake2b(blob, digest_size=16).hexdigest()


class FeatureCache:
    """Reads and writes feature banks under ``<root>/<key>.npz``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        return self.root / f"features-{key}.npz"

    def load(self, extractor: Any, questions: list[str]) -> FeatureBank | None:
        path = self.path_for(cache_key(extractor, questions))
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            all_layers = data["all_layers"]
            cached_questions = [str(q) for q in data["questions"]]
            extractor_name = str(data["extractor_name"][0])
        # Belt and braces: the key already covers the questions, but a hash
        # collision or a hand-copied cache file would be caught here.
        if cached_questions != questions:
            return None
        return FeatureBank(
            questions=questions, all_layers=all_layers, extractor_name=extractor_name
        )

    def save(self, extractor: Any, bank: FeatureBank) -> Path:
        path = self.path_for(cache_key(extractor, bank.questions))
        # np.savez_compressed on float32 hidden states gets very little, and
        # costs real time on a 100MB array, so stay uncompressed.
        np.savez(
            path,
            all_layers=bank.all_layers.astype(np.float32),
            questions=np.array(bank.questions, dtype=object).astype("U"),
            extractor_name=np.array([bank.extractor_name], dtype="U"),
        )
        return path

    def stats(self) -> dict[str, Any]:
        files = sorted(self.root.glob("features-*.npz"))
        total = sum(f.stat().st_size for f in files)
        return {
            "n_files": len(files),
            "total_bytes": total,
            "total_mb": round(total / 1e6, 1),
            "files": [f.name for f in files],
        }

    def clear(self) -> int:
        """Remove every cached bank. Returns the count removed."""
        files = list(self.root.glob("features-*.npz"))
        for f in files:
            f.unlink()
        return len(files)


def build_bank(
    extractor: Any,
    questions: list[str],
    cache: FeatureCache | None = None,
    show_progress: bool = False,
) -> FeatureBank:
    """Get a feature bank, from cache when possible.

    The single entry point for feature computation. Everything else in the
    project goes through here so there is exactly one place where a cache miss
    can turn into a GPU pass.
    """
    if cache is not None:
        hit = cache.load(extractor, questions)
        if hit is not None:
            if show_progress:
                print(f"  feature cache HIT  {extractor.name} ({hit.all_layers.shape})")
            return hit
    if show_progress:
        print(f"  feature cache MISS {extractor.name}: computing {len(questions)} rows")

    if hasattr(extractor, "encode_all_layers"):
        try:
            all_layers = extractor.encode_all_layers(questions, show_progress=show_progress)
        except TypeError:
            all_layers = extractor.encode_all_layers(questions)
    else:
        # A single-layer extractor still produces a valid 3-D bank with one entry.
        all_layers = extractor.encode(questions)[None, :, :]

    bank = FeatureBank(
        questions=list(questions),
        all_layers=np.asarray(all_layers, dtype=np.float32),
        extractor_name=extractor.name,
    )
    if cache is not None:
        cache.save(extractor, bank)
    return bank

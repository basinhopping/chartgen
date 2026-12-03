#!/usr/bin/env python
"""List and reclaim space from chartgen's HuggingFace model cache, safely.

    python scripts/hf_cache.py                        # list, nothing is deleted
    python scripts/hf_cache.py --delete 'Qwen2.5-3B'  # dry run, shows the plan
    python scripts/hf_cache.py --delete 'Qwen2.5-3B' --yes   # actually delete
    python scripts/hf_cache.py --keep-needed          # what the project still needs

WHY A SCRIPT AND NOT rm -rf. Two reasons, and the second is the important one.

Model weights are not data. A deleted checkpoint costs a re-download and
nothing else, which is why this is safe in a way that deleting results never
is. But the node holds TWO HuggingFace caches belonging to two different
projects:

    ~/.cache/huggingface     chartgen       (leading dot)
    ~/cache/huggingface      affective computing, Whisper large-v3   (no dot)

Those differ by one character. An `rm -rf` with a slipped dot would delete the
weights an accepted paper's runs depend on, and a tired copy-paste at 2am is
exactly how that happens. So this script refuses to operate on the dotless path
at all, and refuses to delete any repository that is not on chartgen's own
allowlist, whatever pattern is passed.

ALLOWLIST, not blocklist. A blocklist protects what you remembered to name. An
allowlist protects everything you forgot. Only Qwen and BAAI/bge repositories
can be deleted here, because those are the only families chartgen downloads.
Anything else is reported and skipped, including models this script has never
heard of.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

#: Only these families can ever be deleted by this script. Chartgen's decoder
#: arms are Qwen, its encoder arm is bge, and it downloads nothing else.
DELETABLE_PREFIXES = ("models--Qwen--", "models--BAAI--")

#: Paths this script refuses outright. The affect project's cache differs from
#: chartgen's by a single leading dot.
FORBIDDEN_SUBSTRINGS = (
    "/cache/huggingface",      # matched only when NOT preceded by a dot; see _check
)

#: What the project currently needs, so --keep-needed can say what is surplus.
#: Update this when break_run.sh changes which checkpoints it uses.
NEEDED = (
    "models--Qwen--Qwen2.5-1.5B",            # decoder arm, LoRA backbone
    "models--Qwen--Qwen2.5-1.5B-Instruct",   # the rewriter
    "models--BAAI--bge-base-en-v1.5",        # encoder arm, and the chunk embedder
)


def default_cache() -> Path:
    """Chartgen's cache, honouring HF_HOME if the environment sets it."""
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _check_cache_path(path: Path) -> None:
    """Refuse a cache path that is not chartgen's. Raises SystemExit."""
    resolved = str(path.expanduser().resolve())
    home = str(Path.home().resolve())

    # The one that matters: ~/cache/huggingface, the affect project's cache,
    # which differs from chartgen's by a leading dot.
    affect = str((Path.home() / "cache" / "huggingface").resolve())
    if resolved == affect or resolved.startswith(affect + os.sep):
        raise SystemExit(
            f"REFUSING: {path} is the affective-computing project's cache\n"
            f"  ({affect}), not chartgen's ({default_cache()}).\n"
            f"  Those differ by one leading dot. This script will not touch it."
        )
    if not resolved.startswith(home + os.sep):
        raise SystemExit(f"REFUSING: {path} is outside your home directory")
    if "huggingface" not in resolved:
        raise SystemExit(
            f"REFUSING: {path} does not look like a HuggingFace cache"
        )


def referenced_blobs(path: Path) -> set[Path]:
    """Every real file a repository's snapshots point at.

    On this node the cache keeps ONE shared blob directory, ``hub/blobs``, and
    each ``models--*/snapshots/`` entry is a symlink into it. ``du`` therefore
    reports 11 MB for a repository whose weights are 3.1 GB, and -- the part
    that matters -- deleting the ``models--*`` directory removes only the
    symlinks and reclaims nothing at all. The blob stays, orphaned, still
    occupying the disk.
    
    An earlier version of this script did exactly that: it would have reported
    "reclaiming 12 MB" for the 3B and freed nothing, which is worse than
    refusing, because it looks like it worked.
    """
    out: set[Path] = set()
    for root, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            p = Path(root) / name
            try:
                real = p.resolve()
            except OSError:
                continue
            if real.is_file() and real != p:
                out.add(real)
    return out


def dir_size(path: Path) -> int:
    """Bytes under ``path``, following the cache's blob symlinks to real files.

    The HF cache stores one copy per blob and symlinks snapshots at it, so a
    naive walk that follows every link double-counts. Counting only real files,
    by inode, gives the space actually reclaimed by deleting the directory.
    """
    seen: set[tuple[int, int]] = set()
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            p = Path(root) / name
            try:
                st = p.stat()           # resolves symlinks to the blob
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += st.st_size
    return total


def human(n: int) -> str:
    x = float(n)
    for unit in ("B", "K", "M", "G", "T"):
        if x < 1024 or unit == "T":
            return f"{x:.1f}{unit}"
        x /= 1024
    return f"{x:.1f}T"


def repos(cache: Path) -> list[dict]:
    if not cache.is_dir():
        return []
    out = []
    for child in sorted(cache.iterdir()):
        if not child.is_dir() or not child.name.startswith("models--"):
            continue
        deletable = child.name.startswith(DELETABLE_PREFIXES)
        # Size by following symlinks to the real blobs, deduplicated by
        # inode, which is what deleting this repository would actually free.
        # du's number (the symlinks themselves) is off by three orders of
        # magnitude on this layout.
        out.append({
            "dir": child,
            "name": child.name,
            "pretty": child.name.replace("models--", "").replace("--", "/"),
            "bytes": dir_size(child),
            "deletable": deletable,
            "needed": child.name in NEEDED,
        })
    return sorted(out, key=lambda r: -r["bytes"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=None,
                    help=f"cache hub directory (default {default_cache()})")
    ap.add_argument("--delete", action="append", default=[],
                    help="substring of a repo to delete, e.g. 'Qwen2.5-3B'. "
                         "Repeatable. Dry run unless --yes.")
    ap.add_argument("--yes", action="store_true",
                    help="actually delete. Without it, the plan is printed only.")
    ap.add_argument("--keep-needed", action="store_true",
                    help="propose deleting every deletable repo the project "
                         "does not currently need")
    args = ap.parse_args(argv)

    cache = Path(args.cache).expanduser() if args.cache else default_cache()
    _check_cache_path(cache)

    rows = repos(cache)
    if not rows:
        print(f"no model repositories in {cache}")
        return 0

    total = sum(r["bytes"] for r in rows)
    print(f"\n{cache}")
    print(f"{len(rows)} repositories, {human(total)} total\n")
    print(f"  {'size':>8}  {'status':<22}  repository")
    print("  " + "-" * 62)
    for r in rows:
        if not r["deletable"]:
            status = "PROTECTED (not ours)"
        elif r["needed"]:
            status = "needed by the project"
        else:
            status = "deletable, not needed"
        print(f"  {human(r['bytes']):>8}  {status:<22}  {r['pretty']}")

    targets: list[dict] = []
    if args.keep_needed:
        targets = [r for r in rows if r["deletable"] and not r["needed"]]
    for pattern in args.delete:
        for r in rows:
            if pattern.lower() in r["name"].lower() and r not in targets:
                if not r["deletable"]:
                    print(f"\nREFUSING {r['pretty']}: not a Qwen or bge "
                          f"repository, so not something chartgen downloaded.")
                    continue
                targets.append(r)

    if not targets:
        if args.delete or args.keep_needed:
            print("\nnothing matched")
        else:
            print(f"\nnothing deleted. Pass --delete PATTERN or --keep-needed.")
            protected = sum(r["bytes"] for r in rows if not r["deletable"])
            if protected:
                print(f"{human(protected)} is in repositories this script "
                      f"will not touch.")
        return 0

    freed = sum(r["bytes"] for r in targets)
    print(f"\n{'WOULD DELETE' if not args.yes else 'DELETING'} "
          f"{len(targets)} repositor{'y' if len(targets) == 1 else 'ies'}, "
          f"reclaiming {human(freed)}:")
    for r in targets:
        warn = "  <-- NEEDED, re-downloads on next use" if r["needed"] else ""
        print(f"  {human(r['bytes']):>8}  {r['pretty']}{warn}")

    if not args.yes:
        print("\ndry run. Add --yes to delete.")
        print("These are public checkpoints: deleting one costs a re-download, "
              "not data.")
        return 0

    # Work out which blobs are referenced ONLY by the repositories being
    # deleted. A blob shared with a repository that is staying must survive,
    # which is why this is computed against the keepers rather than assumed.
    target_dirs = {r["dir"] for r in targets}
    keep_refs: set[Path] = set()
    for r in rows:
        if r["dir"] not in target_dirs:
            keep_refs |= referenced_blobs(r["dir"])
    doomed: set[Path] = set()
    for r in targets:
        doomed |= referenced_blobs(r["dir"])
    doomed -= keep_refs

    for r in targets:
        try:
            shutil.rmtree(r["dir"])
            print(f"  deleted {r['pretty']}")
        except OSError as exc:
            print(f"  FAILED {r['pretty']}: {exc}", file=sys.stderr)

    # Then the blobs themselves, without which nothing is actually reclaimed.
    freed_blobs = 0
    for blob in sorted(doomed):
        try:
            n = blob.stat().st_size
            blob.unlink()
            freed_blobs += n
        except OSError as exc:
            print(f"  could not remove blob {blob.name}: {exc}", file=sys.stderr)
    if doomed:
        print(f"  removed {len(doomed)} orphaned blob(s), {human(freed_blobs)}")

    after = sum(x["bytes"] for x in repos(cache))
    print(f"\ncache is now {human(after)}, was {human(total)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

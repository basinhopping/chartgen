#!/usr/bin/env python3
"""Find the concurrency this machine actually sustains, by trying.

``MAX_CONCURRENT_ASKS`` was set from reasoning about VRAM: a 1.5B router plus a
1.5B narrator is about 6.4 GB of 16, so there is room for a few KV caches.
Reasoning is not measurement, and the number that matters on the night is how
many classmates can press ask at once before it degrades. So this walks the
concurrency up a level at a time and reports where it stops being pleasant.

What it measures, per level:

  throughput        answers per second, which is the honest capacity number
  p50 / p95         what a person waits, which is what they actually notice
  errors            anything that did not come back 200
  gpu_mb            peak VRAM, read from nvidia-smi if it is there

and it stops early when a level produces errors, or when p95 crosses
``--max-wait``, because past that the demo is worse rather than bigger.

    python scripts/load_test.py --url http://127.0.0.1:8000 --levels 1,2,4,6,8

Run it against a server started with a HIGH limit, or the server's own
semaphore is what you measure instead of the hardware:

    CHARTGEN_MAX_CONCURRENT=16 python -m chartgen.cli serve ...

The questions are real ones from the corpus, mixed across routes, because a
load test built from one cheap question measures the wrong thing: a textual
question skips SQL generation entirely and is roughly half the work.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

#: Mixed on purpose: numeric questions pay for SQL generation, textual ones pay
#: for embedding and retrieval, hybrid pays for both. A realistic mix is the
#: only mix whose timings mean anything.
QUESTIONS = [
    "What was Apple's total revenue in 2026?",
    "What does Meta say about regulatory risk?",
    "How much did NVIDIA spend on research and development in 2025?",
    "What risks does Netflix describe about competition?",
    "Compare total assets for Apple and Microsoft in 2025",
    "What does Broadcom say about customer concentration?",
    "Show Oracle's operating income by fiscal year",
    "How does NVIDIA's revenue trend compare with what management says about demand?",
    "What was Cisco's cost of revenue in 2025?",
    "What does Apple say about App Store regulation?",
    "What were Meta's total liabilities in 2025?",
    "What does Amazon say about competition in cloud?",
]


def gpu_mb() -> int | None:
    """Peak VRAM in use, or None where nvidia-smi is not available."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return max(int(x) for x in out.stdout.split() if x.isdigit())
    except Exception:
        pass
    return None


def ask(url: str, question: str, timeout: float) -> tuple[float, str | None]:
    """One question. Returns its latency and an error string, if any."""
    body = json.dumps({"question": question}).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/ask", data=body,
        headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.load(response)
        elapsed = time.perf_counter() - started
        if payload.get("error"):
            return elapsed, str(payload["error"])[:90]
        return elapsed, None
    except urllib.error.HTTPError as exc:
        return time.perf_counter() - started, f"HTTP {exc.code}"
    except Exception as exc:
        return time.perf_counter() - started, f"{type(exc).__name__}: {exc}"[:90]


def run_level(url: str, n: int, rounds: int, timeout: float) -> dict:
    """``n`` questions at once, ``rounds`` times."""
    latencies: list[float] = []
    errors: list[str] = []
    lock = threading.Lock()
    peak = gpu_mb() or 0

    def worker(i: int) -> None:
        elapsed, error = ask(url, QUESTIONS[i % len(QUESTIONS)], timeout)
        with lock:
            latencies.append(elapsed)
            if error:
                errors.append(error)

    started = time.perf_counter()
    index = 0
    for _ in range(rounds):
        threads = [threading.Thread(target=worker, args=(index + k,))
                   for k in range(n)]
        index += n
        for t in threads:
            t.start()
        mid = gpu_mb()
        if mid:
            peak = max(peak, mid)
        for t in threads:
            t.join()
    wall = time.perf_counter() - started

    ordered = sorted(latencies)
    return {
        "concurrency": n,
        "answers": len(latencies),
        "wall": wall,
        "throughput": len(latencies) / wall if wall else 0.0,
        "p50": statistics.median(ordered) if ordered else 0.0,
        "p95": ordered[max(0, int(len(ordered) * 0.95) - 1)] if ordered else 0.0,
        "slowest": ordered[-1] if ordered else 0.0,
        "errors": errors,
        "gpu_mb": peak or None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--levels", default="1,2,4,6,8",
                    help="concurrency levels to try, in order")
    ap.add_argument("--rounds", type=int, default=2,
                    help="batches per level; more is steadier and slower")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-wait", type=float, default=30.0,
                    help="stop once p95 crosses this, in seconds")
    args = ap.parse_args(argv)

    levels = [int(x) for x in args.levels.split(",") if x.strip()]

    print("=" * 78)
    print("load test")
    print("=" * 78)
    print(f"  server     {args.url}")
    print(f"  levels     {levels}, {args.rounds} round(s) each")
    print(f"  stopping   when a level errors, or p95 exceeds {args.max_wait:.0f}s")
    base = gpu_mb()
    if base:
        print(f"  gpu now    {base} MB in use")
    print()
    print(f"  {'at once':>8}  {'answers':>8}  {'per sec':>8}  {'p50':>8}  "
          f"{'p95':>8}  {'slowest':>8}  {'gpu MB':>8}  errors")
    print("  " + "-" * 74)

    results = []
    for n in levels:
        r = run_level(args.url, n, args.rounds, args.timeout)
        results.append(r)
        print(f"  {r['concurrency']:>8}  {r['answers']:>8}  "
              f"{r['throughput']:>8.2f}  {r['p50']:>7.1f}s  {r['p95']:>7.1f}s  "
              f"{r['slowest']:>7.1f}s  "
              f"{(str(r['gpu_mb']) if r['gpu_mb'] else '-'):>8}  "
              f"{len(r['errors'])}")
        if r["errors"]:
            for e in r["errors"][:3]:
                print(f"           {e}")
            print(f"\n  stopped: level {n} produced errors")
            break
        if r["p95"] > args.max_wait:
            print(f"\n  stopped: p95 of {r['p95']:.1f}s is past the "
                  f"{args.max_wait:.0f}s you said was acceptable")
            break

    clean = [r for r in results if not r["errors"] and r["p95"] <= args.max_wait]
    print()
    if not clean:
        print("  nothing completed cleanly. Is the server running?")
        return 1

    best = max(clean, key=lambda r: r["throughput"])
    safe = max(clean, key=lambda r: r["concurrency"])
    print(f"  highest throughput at {best['concurrency']} at once: "
          f"{best['throughput']:.2f} answers/sec")
    print(f"  highest level that stayed under {args.max_wait:.0f}s p95: "
          f"{safe['concurrency']}")
    print()
    print(f"  Suggested setting:  CHARTGEN_MAX_CONCURRENT={safe['concurrency']}")
    print()
    print("  Read it as capacity, not comfort. Throughput is bounded by the one")
    print("  GPU, so past a point more concurrency only spreads the same work")
    print("  over more people waiting. The level to ship is the largest one")
    print("  whose p95 you would be happy standing in front of.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

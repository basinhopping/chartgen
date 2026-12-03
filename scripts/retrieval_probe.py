#!/usr/bin/env python
"""Does retrieval discriminate between questions, or return the same chunks?

Retrieval is the one stage of this pipeline with **no evaluation at all**.
``eval/metrics.py`` is entirely router classification; ``eval/ablation.py``
toggles retrieval on and off but never asks whether what comes back is relevant.
So the first real textual answer, on 2026-11-09, was the first look anyone had
taken at an actual retrieved passage, and the top hit for "How does Microsoft
describe its competitive risks?" was this:

    ITEM 1A. RISK FACTORS Our operations and financial results are subject to
    various risks and uncertainties, including those described below, that could
    adversely affect our business, operations, financial condition, ...

That is the opening boilerplate of Item 1A. Every 10-K has one, it says nothing
about any specific risk, and it is semantically close to *any* question about
risk. If it leads every query, retrieval is returning text that looks right and
discriminates nothing, and the demo would look fine because passages exist.

What this measures
------------------
Without relevance labels, precision is not computable. Two things are, and both
are diagnostic:

**Discrimination.** How much do the top-k sets overlap across *unrelated*
questions? If the same chunks answer "supply chain risk" and "labour relations",
the embedding is not separating them. Reported as mean pairwise Jaccard overlap
and as the chunks that appear for the most questions.

**Preamble bias.** How often does ``chunk_index == 0`` appear in the top-k?
Chunk 0 of a section is its introduction, which is generic by construction.

Neither needs a labelled set, which is why they are worth having now rather than
after one is built.

    python scripts/retrieval_probe.py --gpu 3
    python scripts/retrieval_probe.py --gpu 3 --top-k 5 --show 2
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _pin_gpu(argv: list[str]) -> None:
    for i, token in enumerate(argv):
        if token == "--gpu" and i + 1 < len(argv):
            os.environ["CUDA_VISIBLE_DEVICES"] = argv[i + 1]
            return
        if token.startswith("--gpu="):
            os.environ["CUDA_VISIBLE_DEVICES"] = token.split("=", 1)[1]
            return


_pin_gpu(sys.argv[1:])

from chartgen.config import Settings  # noqa: E402

#: Deliberately spread across companies and topics. If retrieval works, the
#: supply-chain question and the labour question should return disjoint chunks.
QUESTIONS = [
    "What does Apple say about supply chain disruption?",
    "How does Microsoft describe its competitive risks?",
    "What does Nvidia say about export controls?",
    "How does Amazon describe labour relations?",
    "What does Apple say about foreign currency exchange rates?",
    "What does Microsoft say about cybersecurity and data breaches?",
    "How does Intel describe manufacturing capacity?",
    "What does Netflix say about content costs?",
    "How does Adobe describe subscription revenue risk?",
    "What does Cisco say about tariffs and trade policy?",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--show", type=int, default=3,
                    help="how many passages to print per question")
    ap.add_argument("--chars", type=int, default=110)
    ap.add_argument("--embedder", default="bge", choices=["bge", "hash"],
                    help="must match whatever embedded the chunks")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    from chartgen.db.engine import connect_readonly
    from chartgen.ingest.embed import build_embedder
    from chartgen.specialists.retrieval_specialist import RetrievalSpecialist

    settings = Settings.load()

    def connect():
        return connect_readonly(settings)

    if args.embedder == "bge":
        embedder = build_embedder(
            "bge", model_name=settings.embed_model,
            device=settings.resolve_device(), max_length=settings.embed_max_tokens,
        )
    else:
        embedder = build_embedder("hash", dim=settings.embed_dim)

    specialist = RetrievalSpecialist(
        embedder=embedder, connect=connect, top_k=args.top_k)
    try:
        specialist.load_tickers()
    except Exception as exc:
        print(f"(load_tickers failed: {exc})")

    started = time.time()
    results: list[dict] = []
    print("=" * 94)
    print(f"RETRIEVAL PROBE  top_k={args.top_k}  embedder={args.embedder}")
    print("=" * 94)

    for question in QUESTIONS:
        result = specialist.run(question)
        ids = [p.chunk_id for p in result.passages]
        results.append({
            "question": question,
            "ok": result.ok,
            "error": result.error,
            "filters": result.filters,
            "chunk_ids": ids,
            "passages": [{
                "chunk_id": p.chunk_id,
                "ticker": p.ticker,
                "section": p.section,
                "fiscal_year": p.fiscal_year,
                "chunk_index": p.chunk_index,
                "similarity": round(p.similarity, 4),
                "head": p.content[:300].replace("\n", " "),
            } for p in result.passages],
        })
        print(f"\n{question}")
        if not result.ok:
            print(f"  FAILED: {result.error}")
            continue
        print(f"  filters {result.filters}  n={len(result.passages)}")
        for p in result.passages[:args.show]:
            flag = "  <- chunk 0, section preamble" if p.chunk_index == 0 else ""
            print(f"    sim {p.similarity:.4f}  {p.ticker or '?':<6} "
                  f"{p.section} FY{p.fiscal_year} #{p.chunk_index}{flag}")
            print(f"      {p.content[:args.chars].replace(chr(10), ' ')!r}")

    # ------------------------------------------------------------ discrimination
    ok = [r for r in results if r["ok"] and r["chunk_ids"]]
    print("\n" + "=" * 94)
    print("DISCRIMINATION: do unrelated questions return the same chunks?")
    print("=" * 94)
    if len(ok) < 2:
        print("  not enough successful queries to compare")
    else:
        overlaps = []
        for a, b in itertools.combinations(ok, 2):
            sa, sb = set(a["chunk_ids"]), set(b["chunk_ids"])
            jaccard = len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0
            overlaps.append((jaccard, a["question"], b["question"]))
        overlaps.sort(reverse=True)
        mean = sum(o[0] for o in overlaps) / len(overlaps)
        print(f"  mean pairwise Jaccard overlap of top-{args.top_k}: {mean:.4f}")
        print("  0.0 means every question got entirely different chunks.")
        print("  1.0 means retrieval ignored the question.")
        print("\n  most overlapping pairs:")
        for jaccard, qa, qb in overlaps[:4]:
            print(f"    {jaccard:.3f}  {qa[:40]!r}")
            print(f"           {qb[:40]!r}")

        counts: dict[int, int] = {}
        meta: dict[int, dict] = {}
        for r in ok:
            for p in r["passages"]:
                counts[p["chunk_id"]] = counts.get(p["chunk_id"], 0) + 1
                meta[p["chunk_id"]] = p
        hot = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
        print(f"\n  chunks returned for the most questions (of {len(ok)}):")
        for chunk_id, n in hot:
            p = meta[chunk_id]
            marker = " [PREAMBLE]" if p["chunk_index"] == 0 else ""
            print(f"    {n}/{len(ok)} questions  chunk {chunk_id}  "
                  f"{p['ticker']} {p['section']} #{p['chunk_index']}{marker}")
            print(f"      {p['head'][:120]!r}")

        n_slots = sum(len(r["passages"]) for r in ok)
        n_preamble = sum(1 for r in ok for p in r["passages"] if p["chunk_index"] == 0)
        n_lead = sum(1 for r in ok if r["passages"][0]["chunk_index"] == 0)
        print(f"\n  PREAMBLE BIAS")
        print(f"    chunk 0 in top-{args.top_k}: {n_preamble}/{n_slots} slots "
              f"({n_preamble / n_slots:.1%})")
        print(f"    chunk 0 ranked FIRST:      {n_lead}/{len(ok)} questions")
        if n_lead > len(ok) / 2:
            print("    >>> a section's opening boilerplate leads the majority of "
                  "queries. It is generic by construction, so this is retrieval "
                  "returning text that looks right and discriminates nothing.")

    out_path = Path(args.out) if args.out else (
        REPO / "artifacts" / "retrieval" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "args": vars(args), "results": results,
        "elapsed_seconds": round(time.time() - started, 1),
    }, indent=2, default=str), encoding="utf-8")
    print(f"\nreport  {out_path}")
    print(f"elapsed {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

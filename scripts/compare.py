"""Read run records and report metrics with intervals, plus paired comparisons.

The sweep table prints one metric. This reads the saved records and shows
several side by side with their 95% intervals, and does the paired test that
decides whether two configurations actually differ.

    python scripts/compare.py layer_sweep
    python scripts/compare.py layer_sweep --metrics accuracy acc_contrastive ece_uniform
    python scripts/compare.py layer_sweep --paired layer=21 layer=28 --metric acc_contrastive
    python scripts/compare.py --list

Why paired. Seed-to-seed variance on a template-disjoint split is large and
SHARED: a seed that holds out hard templates is hard for every configuration.
Comparing two marginal means throws that away and buries a real difference under
common noise. Differencing within each seed removes it. A difference that
survives the paired test is a difference; one that does not is not reportable,
however suggestive the means look.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from chartgen.experiment.seeds import SeedAggregate, compare_paired, summarize_values

DEFAULT_METRICS = ("accuracy", "acc_easy", "acc_contrastive", "ece_uniform", "temperature")


def load_records(root: Path, experiment: str | None = None) -> list[dict[str, Any]]:
    out = []
    for path in sorted(root.glob("*/record.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if experiment and data.get("experiment") != experiment:
            continue
        out.append(data)
    return out


#: Rendered in a label for an axis a record has no value for. A key that some
#: records carry and others do not is a real difference -- usually one run
#: predating a config field -- and hiding it makes two different configs print
#: the same label.
UNSET = "<unset>"


def label_for(config: dict[str, Any], axes: list[str] | None = None) -> str:
    """Short label built from the config fields that actually vary."""
    skip = {"seeds", "config_id", "backend", "max_epochs", "run_gate", "split",
            "model", "batch_size", "n_train", "arm", "pooling", "layer"}
    keys = axes if axes else [k for k in sorted(config) if k not in skip]
    # Absent keys are rendered, not skipped. Skipping them printed one label for
    # two configs: 24 records carrying per_class=200 and 24 predating that field
    # collided pairwise, so the table had 48 rows under 24 distinct labels, the
    # sort order meant nothing, and every --paired selector was ambiguous.
    parts = [f"{k}={config[k]}" if k in config else f"{k}={UNSET}" for k in keys]
    return " ".join(parts) or "(default)"


def varying_axes(records: list[dict[str, Any]]) -> list[str]:
    """Config keys whose value differs across records.

    Presence counts as a value. Iterating only over each record's own keys
    misses a field that some records lack entirely: the value set comes out as a
    single entry and the key looks constant, when in fact it is the one thing
    separating two groups of records.
    """
    all_keys = {
        k for r in records for k in (r.get("config") or {})
        if k not in {"seeds", "config_id"}
    }
    seen: dict[str, set] = {k: set() for k in all_keys}
    for r in records:
        config = r.get("config") or {}
        for k in all_keys:
            seen[k].add(str(config[k]) if k in config else UNSET)
    return [k for k, v in sorted(seen.items()) if len(v) > 1]


def aggregate_from_record(record: dict[str, Any]) -> SeedAggregate:
    """Rebuild a SeedAggregate from a saved record's per-seed history."""
    per_seed = ((record.get("history") or {}).get("per_seed")) or []
    agg = SeedAggregate(mode="confirm", seeds=[r.get("seed") for r in per_seed])
    agg.per_seed = per_seed
    keys: list[str] = []
    for row in per_seed:
        for k, v in row.items():
            if k != "seed" and isinstance(v, (int, float)) and not isinstance(v, bool):
                if k not in keys:
                    keys.append(k)
    for k in keys:
        agg.stats[k] = summarize_values(k, [r.get(k) for r in per_seed if k in r])
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", help="experiment name")
    ap.add_argument("--runs", default="artifacts/runs")
    ap.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    ap.add_argument("--metric", default="accuracy", help="metric for --paired")
    ap.add_argument("--paired", nargs=2, metavar=("A", "B"),
                    help="two configs as comma-separated key=value selectors, "
                         "e.g. layer=21 layer=28 or layer=28,pooling=mean "
                         "layer=28,pooling=last")
    ap.add_argument("--sort", default=None, help="metric to sort by (default: first)")
    ap.add_argument("--list", action="store_true", help="list experiments and exit")
    ap.add_argument("--where", default=None,
                    help="keep only configs matching comma-separated key=value, "
                         "e.g. --where per_class=200 (use <unset> for a missing key)")
    args = ap.parse_args(argv)

    root = Path(args.runs)
    if not root.is_dir():
        print(f"no such directory: {root}")
        return 1

    if args.list or not args.experiment:
        names: dict[str, int] = {}
        for r in load_records(root):
            names[r.get("experiment", "?")] = names.get(r.get("experiment", "?"), 0) + 1
        print("experiments in", root)
        for name, count in sorted(names.items()):
            print(f"  {name:24s} {count} record(s)")
        return 0

    records = load_records(root, args.experiment)
    if not records:
        print(f"no records for experiment {args.experiment!r} in {root}")
        return 1

    axes = varying_axes(records)
    rows = []
    for record in records:
        agg = aggregate_from_record(record)
        if not agg.per_seed:
            # Older single-run records keep flat metrics without per-seed history.
            continue
        rows.append((label_for(record.get("config") or {}, axes), agg, record))

    if not rows:
        print(f"records for {args.experiment!r} have no per-seed history to aggregate")
        return 1

    # ------------------------------------------------------------------
    # Corpus check. Accuracy from two different question corpora is not
    # comparable, and the rows give no hint of it -- they sit in the same table
    # looking like a sequence of results. Adding one template is enough.
    #
    # Records written before the fingerprint existed have no corpus field. They
    # are reported as "unknown" rather than assumed to match, because assuming
    # is the failure mode this check exists to prevent.
    # ------------------------------------------------------------------
    def corpus_of(record: dict[str, Any]) -> str:
        env = record.get("environment") or {}
        fp = env.get("corpus")
        if isinstance(fp, dict):
            return str(fp.get("corpus") or "unknown")
        return "unknown"

    corpora: dict[str, list[str]] = {}
    for label, _, record in rows:
        corpora.setdefault(corpus_of(record), []).append(label)

    if len(corpora) > 1 and not (args.where and "corpus=" in args.where):
        print(f"\n!! {len(corpora)} DIFFERENT QUESTION CORPORA in "
              f"{args.experiment!r}. These numbers are not comparable.")
        for fp, labels in sorted(corpora.items()):
            shown = ", ".join(labels[:4]) + (" ..." if len(labels) > 4 else "")
            print(f"     corpus {fp}: {len(labels)} config(s)   {shown}")
        print(f"   A corpus change alters the questions, so it alters every "
              f"accuracy. Refusing to print\n   a table that invites a "
              f"cross-corpus comparison. Pick one:")
        for fp in sorted(corpora):
            print(f"       --where corpus={fp}")
        if args.paired:
            print("   --paired refused for the same reason.")
        return 1

    only = next(iter(corpora))
    if only == "unknown":
        print("\nnote: these records predate the corpus fingerprint, so the "
              "question corpus\n      cannot be verified from the record. They "
              "were all produced on the\n      73-template corpus "
              "(artifacts/findings/002). Newly written records\n      carry the "
              "fingerprint and are checked automatically.")

    if args.where:
        want = {}
        for part in args.where.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise SystemExit(f"--where term {part!r} is not key=value")
            k, v = part.split("=", 1)
            want[k.strip()] = v.strip()

        def keeps(record: dict[str, Any]) -> bool:
            cfg = record.get("config") or {}
            for k, v in want.items():
                # `corpus` is not a config field -- it lives in the environment
                # snapshot, because a run is subject to a corpus rather than
                # choosing one. Exposing it here is what makes an experiment
                # that accidentally spans two corpora recoverable instead of
                # merely blocked.
                have = corpus_of(record) if k == "corpus" else (
                    str(cfg[k]) if k in cfg else UNSET)
                if have != v:
                    return False
            return True

        before = len(rows)
        rows = [r for r in rows if keeps(r[2])]
        if not rows:
            print(f"\n--where {args.where} matched none of the {before} configs")
            return 1
        print(f"\n--where {args.where}: kept {len(rows)} of {before} configs")
        # Axes are recomputed on the surviving rows: a key pinned by --where no
        # longer varies, so leaving it in the label is noise.
        axes = varying_axes([r[2] for r in rows])
        rows = [(label_for(r[2].get("config") or {}, axes), r[1], r[2]) for r in rows]

    duplicate_labels = {
        label for label in (r[0] for r in rows)
        if [r[0] for r in rows].count(label) > 1
    }
    if duplicate_labels:
        print(f"\n!! {len(duplicate_labels)} LABEL(S) APPEAR MORE THAN ONCE. Two "
              f"configs that print the same label cannot be told apart in this "
              f"table,\n   the sort order between them is arbitrary, and every "
              f"--paired selector naming one is ambiguous. Offending labels:")
        for label in sorted(duplicate_labels):
            dupes = [r for r in rows if r[0] == label]
            print(f"     {label}   ({len(dupes)} configs)")
            keys = sorted({k for r in dupes for k in (r[2].get("config") or {})})
            for k in keys:
                values = {str((r[2].get("config") or {}).get(k, UNSET)) for r in dupes}
                if len(values) > 1:
                    print(f"         differ on {k}: {sorted(values)}")
        print("   Narrow with --where, or remove the superseded records.")
        return 1

    # ------------------------------------------------------------------
    # Corpus check. Accuracy from two different question corpora is not
    # comparable, and the rows give no hint of it -- they sit in the same table
    # looking like a sequence of results. Adding one template is enough.
    #
    # Records written before the fingerprint existed have no corpus field. They
    # are reported as "unknown" rather than assumed to match, because assuming
    # is the failure mode this check exists to prevent.
    # ------------------------------------------------------------------
    def corpus_of(record: dict[str, Any]) -> str:
        env = record.get("environment") or {}
        fp = env.get("corpus")
        if isinstance(fp, dict):
            return str(fp.get("corpus") or "unknown")
        return "unknown"

    corpora: dict[str, list[str]] = {}
    for label, _, record in rows:
        corpora.setdefault(corpus_of(record), []).append(label)

    if len(corpora) > 1 and not (args.where and "corpus=" in args.where):
        print(f"\n!! {len(corpora)} DIFFERENT QUESTION CORPORA in "
              f"{args.experiment!r}. These numbers are not comparable.")
        for fp, labels in sorted(corpora.items()):
            shown = ", ".join(labels[:4]) + (" ..." if len(labels) > 4 else "")
            print(f"     corpus {fp}: {len(labels)} config(s)   {shown}")
        print(f"   A corpus change alters the questions, so it alters every "
              f"accuracy. Refusing to print\n   a table that invites a "
              f"cross-corpus comparison. Pick one:")
        for fp in sorted(corpora):
            print(f"       --where corpus={fp}")
        if args.paired:
            print("   --paired refused for the same reason.")
        return 1

    only = next(iter(corpora))
    if only == "unknown":
        print("\nnote: these records predate the corpus fingerprint, so the "
              "question corpus\n      cannot be verified from the record. They "
              "were all produced on the\n      73-template corpus "
              "(artifacts/findings/002). Newly written records\n      carry the "
              "fingerprint and are checked automatically.")

    sort_metric = args.sort or args.metrics[0]
    rows.sort(key=lambda r: -(r[1].stats[sort_metric].mean
                              if sort_metric in r[1].stats else float("-inf")))

    width = max(len(r[0]) for r in rows)
    header = f"{'config':<{width}}"
    for m in args.metrics:
        header += f"  {m:>24}"
    header += "   n"
    print(f"\n{args.experiment}   ({len(rows)} configs, sorted by {sort_metric})")
    print(header)
    print("-" * len(header))
    for label, agg, _ in rows:
        line = f"{label:<{width}}"
        n = 0
        for m in args.metrics:
            if m in agg.stats:
                stat = agg.stats[m]
                n = max(n, stat.n)
                line += f"  {stat.format(4):>24}"
            else:
                line += f"  {'-':>24}"
        print(line + f"   {n}")

    print("\nmean +/- half-width of the 95% t-interval over seeds.")
    print("Overlapping intervals do NOT establish a difference; use --paired.")

    if args.paired:
        def parse(spec: str) -> dict[str, str]:
            # Comma-separated so a multi-axis sweep can be pinned down. A single
            # key=value on a two-axis sweep matches whichever row happens to sort
            # highest, which silently compares different layers when you meant to
            # compare poolings.
            out: dict[str, str] = {}
            for part in spec.split(","):
                part = part.strip()
                if not part:
                    continue
                if "=" not in part:
                    raise SystemExit(f"--paired selector {part!r} is not key=value")
                key, value = part.split("=", 1)
                out[key.strip()] = value.strip()
            return out

        want_a, want_b = (parse(s) for s in args.paired)

        def find(want: dict[str, str]):
            matches = []
            for label, agg, record in rows:
                cfg = {k: str(v) for k, v in (record.get("config") or {}).items()}
                if all(cfg.get(k) == v for k, v in want.items()):
                    matches.append((label, agg, cfg))
            return matches

        ma, mb = find(want_a), find(want_b)
        for want, matches in ((want_a, ma), (want_b, mb)):
            if not matches:
                print(f"\nno config matched {want}. Varying axes here: {axes}")
                return 1
            if len(matches) > 1:
                # Ambiguity must be an error, not a silent pick: comparing the
                # wrong pair and reporting a verdict is worse than refusing.
                print(f"\n{want} matched {len(matches)} configs; add axes to "
                      f"disambiguate. Candidates:")
                for label, _, cfg in matches:
                    shown = {k: cfg.get(k) for k in axes if k in cfg}
                    print(f"    {shown}")
                return 1
        la, aa, _ = ma[0]
        lb, ab, _ = mb[0]
        cmp = compare_paired(aa, ab, args.metric, la, lb)
        print(f"\npaired comparison on {args.metric}")
        print(f"  {la}: {aa.stats[args.metric].format(4)}")
        print(f"  {lb}: {ab.stats[args.metric].format(4)}")
        print(f"  difference: {cmp.mean_diff:+.4f} "
              f"[{cmp.ci95_lo:+.4f}, {cmp.ci95_hi:+.4f}] over {cmp.n_pairs} shared seeds")
        print(f"  {la} wins {cmp.n_wins_a}/{cmp.n_pairs} seeds")

        # Sign test on the win count, alongside the t-interval on the mean.
        # These answer different questions and can disagree in an informative
        # way: a difference that is small but almost always in the same
        # direction gives an interval spanning zero and a decisive sign test.
        # That is exactly what acc_easy did here -- 6/25 wins, p=0.009, while
        # the magnitude interval was [-0.0345, +0.0088]. Reporting only the
        # interval would have thrown the direction away; reporting only the sign
        # test would overstate a 1.3-point effect.
        wins = cmp.n_wins_a
        losses = cmp.n_losses_a
        ties = cmp.n_ties
        decided = wins + losses
        if ties:
            print(f"  ties: {ties}/{cmp.n_pairs} seeds scored exactly equal "
                  f"(metric at or near ceiling)")
        if decided:
            # Exact two-sided binomial test at p=0.5 on the DECIDED seeds only.
            # Ties carry no directional information and must be dropped, not
            # charged to one side. Charging them as losses understated
            # acc_contrastive_textual by an order of magnitude in p.
            from math import comb

            k = min(wins, losses)
            tail = sum(comb(decided, i) for i in range(0, k + 1)) / (2 ** decided)
            p_sign = min(1.0, 2.0 * tail)
            direction = la if wins > losses else lb
            print(f"  sign test: {wins}-{losses} on the {decided} decided seeds, "
                  f"p={p_sign:.4f}", end="")
            if p_sign <= 0.05:
                print(f" -- {direction} wins more often than chance")
            else:
                print(" -- consistent with chance")
        else:
            print("  sign test: every seed tied; no directional evidence")

        print(f"  VERDICT: {cmp.verdict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

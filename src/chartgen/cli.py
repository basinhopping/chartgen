"""Command-line entry point.

    chartgen dataset-build          generate the router training set
    chartgen dataset-health         the TF-IDF leakage check (run after template edits)
    chartgen gate                   convergence gate only
    chartgen router-run             one router configuration, N seeds
    chartgen sweep <config.yaml>    a sweep, deadline-aware and resumable
    chartgen db-migrate             apply sql/*.sql
    chartgen db-health              is the database present, migrated, populated
    chartgen ingest                 pull filings from SEC EDGAR into Postgres
    chartgen ask "<question>"       one question through the full pipeline
    chartgen ablation               the five-configuration ablation
    chartgen serve                  the demo server

Every command that produces numbers writes a run record under
``artifacts/runs/`` and prints where it went, so nothing is only on screen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from chartgen.config import Settings


def _print_header(title: str) -> None:
    print(f"\n{title}")
    print("=" * len(title))


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------


def cmd_dataset_build(args: argparse.Namespace) -> int:
    from chartgen.router.datagen import generate, summarize, write_jsonl

    settings = Settings.load()
    settings.ensure_dirs()
    examples = generate(n_per_class=args.per_class, seed=args.seed)
    out = Path(args.out) if args.out else settings.data_dir / "processed" / "router_train.jsonl"
    write_jsonl(examples, out)
    _print_header("Router training set")
    print(json.dumps(summarize(examples), indent=2))
    print(f"\nwrote {len(examples)} examples to {out}")
    return 0


def cmd_dataset_health(args: argparse.Namespace) -> int:
    """TF-IDF leakage check. See artifacts/findings/001_dataset_leakage.md."""
    import numpy as np

    from chartgen.eval.metrics import classify_report
    from chartgen.router.arms import TfidfArm, TfidfConfig, labels_to_indices
    from chartgen.router.datagen import generate, summarize
    from chartgen.router.splits import make_split

    examples = generate(n_per_class=args.per_class, seed=0)
    _print_header("Dataset")
    print(json.dumps(summarize(examples), indent=2))

    _print_header("TF-IDF control: how much of this task is keyword matching?")
    rows: list[dict[str, Any]] = []
    for strategy in ("random", "template_disjoint"):
        per_seed: list[dict[str, float]] = []
        for seed in range(args.seeds):
            split = make_split(examples, strategy, 0.25, seed)
            arm = TfidfArm(TfidfConfig())
            arm.fit(split.train)
            y = labels_to_indices(split.dev)
            pred = arm.predict_proba([e.question for e in split.dev]).argmax(axis=1)
            report = classify_report(
                y, pred,
                subset_masks={
                    "easy": [e.difficulty == "easy" for e in split.dev],
                    "contrastive": [e.difficulty == "contrastive" for e in split.dev],
                },
            )
            per_seed.append({
                "accuracy": report.accuracy,
                "easy": report.subsets.get("easy", {}).get("accuracy", float("nan")),
                "contrastive": report.subsets.get("contrastive", {}).get("accuracy", float("nan")),
            })
        summary = {
            key: (float(np.nanmean([p[key] for p in per_seed])),
                  float(np.nanstd([p[key] for p in per_seed])))
            for key in ("accuracy", "easy", "contrastive")
        }
        rows.append({"split": strategy, **{k: v[0] for k, v in summary.items()}})
        print(f"\n{strategy}")
        for key, (mean, sd) in summary.items():
            print(f"  {key:12s} {mean:.3f} +/- {sd:.3f}")

    print("\nTop features per class (random split, seed 0):")
    split = make_split(examples, "random", 0.25, 0)
    arm = TfidfArm(TfidfConfig())
    arm.fit(split.train)
    for label, feats in arm.top_features(8).items():
        print(f"  {label:9s} " + ", ".join(w for w, _ in feats))

    random_acc = next(r["accuracy"] for r in rows if r["split"] == "random")
    disjoint_acc = next(r["accuracy"] for r in rows if r["split"] == "template_disjoint")
    print()
    if random_acc > 0.95:
        print(
            f"VERDICT: the random split is at ceiling ({random_acc:.3f}). Do not\n"
            f"report random-split numbers for any arm; every method ties there.\n"
            f"Use template_disjoint ({disjoint_acc:.3f}) until the hand-written\n"
            f"test set exists, and report the contrastive subset alongside."
        )
    else:
        print(
            f"VERDICT: the random split is not at ceiling ({random_acc:.3f}), which\n"
            f"differs from the baseline measurement. Templates have changed enough\n"
            f"to re-read artifacts/findings/001_dataset_leakage.md."
        )
    return 0


# ---------------------------------------------------------------------------
# router
# ---------------------------------------------------------------------------


#: The readout each arm uses when --pooling is NOT given.
#:
#: bge is trained with CLS pooling and degrades measurably without it, while a
#: causal LM has no CLS position at all, so last-token is its only sensible
#: default. Those two facts are why --pooling defaults to None rather than to a
#: single value: a shared default of "last" would quietly cripple the encoder,
#: and a shared default of "cls" would quietly cripple the decoder.
#:
#: This used to be handled by hardcoding pooling="cls" in the encoder branch
#: below, which meant --pooling and the `pooling` sweep axis were SILENTLY
#: IGNORED on that arm. arm_pooling duly ran encoder x {last, mean} and produced
#: two results identical to sixteen decimal places under different config_ids.
ARM_DEFAULT_POOLING = {"decoder": "last", "encoder": "cls", "hashed": "last"}


def _build_extractor(args: argparse.Namespace, settings: Settings):
    from chartgen.router.features import build_extractor

    device = settings.resolve_device()
    arm = str(args.arm)

    # None means "not specified", so the arm's own default applies. An explicit
    # value is always honoured, including a deliberately odd one -- sweeping
    # pooling on the encoder is a legitimate experiment and must not be
    # silently overridden.
    pooling = getattr(args, "pooling", None) or ARM_DEFAULT_POOLING.get(arm, "last")

    if arm == "decoder":
        return build_extractor(
            "decoder", model_name=args.model or settings.router_decoder,
            pooling=pooling, device=device, batch_size=args.batch_size,
        )
    if arm == "encoder":
        return build_extractor(
            "encoder", model_name=args.model or settings.embed_model,
            pooling=pooling, device=device, batch_size=args.batch_size,
        )
    return build_extractor("hashed", dim=args.hashed_dim, n_layers=args.hashed_layers)


def cmd_gate(args: argparse.Namespace) -> int:
    from chartgen.router.cache import FeatureCache, build_bank
    from chartgen.router.datagen import generate
    from chartgen.router.train import gate_only

    settings = Settings.load()
    settings.ensure_dirs()
    examples = generate(n_per_class=args.per_class, seed=0)
    extractor = _build_extractor(args, settings)
    cache = FeatureCache(settings.artifact_dir / "cache")
    bank = build_bank(extractor, [e.question for e in examples], cache, show_progress=True)

    _print_header("Convergence gate")
    result = gate_only(examples, bank, layer=_parse_layer(args.layer), n_examples=args.n)
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.passed else 1


def _parse_layer(raw: str) -> Any:
    if raw == "mean":
        return "mean"
    if "," in raw:
        return [int(x) for x in raw.split(",")]
    return int(raw)


def cmd_router_run(args: argparse.Namespace) -> int:
    from chartgen.experiment.registry import Registry, RunRecord, timed
    from chartgen.experiment.resultsdoc import write_results_doc
    from chartgen.experiment.seeds import run_seeds
    from chartgen.router.cache import FeatureCache, build_bank
    from chartgen.router.datagen import generate
    from chartgen.router.head import HeadConfig
    from chartgen.router.train import ExperimentSpec, run_router_experiment

    settings = Settings.load()
    settings.ensure_dirs()
    examples = generate(n_per_class=args.per_class, seed=0)
    extractor = _build_extractor(args, settings)
    cache = FeatureCache(settings.artifact_dir / "cache")
    bank = build_bank(extractor, [e.question for e in examples], cache, show_progress=True)

    layer = _parse_layer(args.layer)
    registry = Registry(settings.artifact_dir / "runs")

    def once(seed: int) -> dict[str, Any]:
        out = run_router_experiment(examples, bank, ExperimentSpec(
            arm=args.arm, layer=layer, split=args.split, n_train=args.n_train,
            seed=seed, head=HeadConfig(backend=args.backend, max_epochs=args.epochs),
        ))
        return {k: v for k, v in out.items() if not k.startswith("_")}

    _print_header(f"Router: arm={args.arm} layer={layer} split={args.split}")
    agg = run_seeds(once, seeds=list(range(args.seeds)), progress=lambda m: print(f"  {m}"))
    print()
    print(agg.table(["accuracy", "macro_f1", "acc_easy", "acc_contrastive",
                     "ece_uniform", "temperature", "wall_seconds"]))

    record = RunRecord(
        experiment=f"router_{args.arm}",
        config={"arm": args.arm, "layer": str(layer), "split": args.split,
                "n_train": args.n_train, "seeds": args.seeds,
                "extractor": extractor.name, "backend": args.backend},
    )
    with timed(record, registry):
        record.metrics = {k: v.mean for k, v in agg.stats.items()}
        record.metrics["_stats"] = {k: v.to_dict() for k, v in agg.stats.items()}
        record.history = {"per_seed": agg.per_seed, "failures": agg.failures}

    doc = settings.artifact_dir / "results" / f"{record.run_id}.md"
    write_results_doc(
        doc, title=f"Router {args.arm} layer {layer}",
        experiment=f"router_{args.arm}", agg=agg, registry=registry,
        exclude_run_id=record.run_id,
        findings=[
            f"accuracy {agg.get('accuracy').format()} on a {args.split} split",
            f"contrastive subset {agg.get('acc_contrastive').format()}",
            f"calibration error {agg.get('ece_uniform').format()}",
        ],
        what_was_done=(
            f"Arm `{args.arm}` ({extractor.name}), layer `{layer}`, split "
            f"`{args.split}`, {args.seeds} seeds, head backend `{args.backend}`."
        ),
        how_i_found_this=(
            "Features were computed once for all layers and cached, then sliced "
            "per layer. The convergence gate ran before training. Temperature "
            "was fitted on the dev split, held out from the head's training."
        ),
        reproduce_command=(
            f"chartgen router-run --arm {args.arm} --layer {args.layer} "
            f"--split {args.split} --seeds {args.seeds}"
        ),
    )
    print(f"\nrun record: {registry.root / record.run_id}")
    print(f"results doc: {doc}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    from chartgen.experiment.deadline import Deadline
    from chartgen.experiment.registry import Registry
    from chartgen.experiment.sweep import configs_from_yaml, run_sweep
    from chartgen.router.cache import FeatureCache, build_bank
    from chartgen.router.datagen import generate
    from chartgen.router.head import HeadConfig
    from chartgen.router.train import ExperimentSpec, run_router_experiment

    settings = Settings.load()
    settings.ensure_dirs()
    experiment, configs, seeds, fixed = configs_from_yaml(args.config)
    from chartgen.experiment.sweep import load_sweep_config

    data_axes = load_sweep_config(args.config).get("axes", {})

    # Resolve per_class BEFORE generating, and record the value actually used.
    #
    # It used to come from argparse and reach the record only indirectly, via
    # the n_train and n_dev metrics. compare.py derives its axes from `config`,
    # so two sweeps run at different --per-class had identical config axes and
    # would be pooled into one table despite having different dev sets. Same
    # class of hole as the missing corpus fingerprint, same fix.
    #
    # A YAML `fixed: per_class:` wins and drives generation, because it is part
    # of the experiment definition. Otherwise the CLI value is written into
    # `fixed` and folded into every config. Recording a per_class that differs
    # from the one generated from would be worse than not recording it at all,
    # so there is exactly one source of truth here.
    if "per_class" in fixed:
        args.per_class = int(fixed["per_class"])
    else:
        from chartgen.experiment.sweep import Config

        fixed["per_class"] = int(args.per_class)
        configs = [
            Config.of(**{**c.as_dict(), "per_class": int(args.per_class)})
            for c in configs
        ]

    examples = generate(n_per_class=args.per_class, seed=0)
    # When `arm` is swept rather than fixed, take the first swept value as the
    # fallback. "hashed" as a default here silently pointed the extractor
    # factory at the no-weights stand-in.
    args.arm = fixed.get("arm") or (
        str(data_axes["arm"][0]) if "arm" in data_axes else "hashed"
    )
    args.model = fixed.get("model")
    # No "last" fallback here. Defaulting to a single pooling at this point
    # bypasses ARM_DEFAULT_POOLING entirely, because an explicit args.pooling is
    # always honoured -- so a sweep that never mentions pooling would hand the
    # encoder last-token pooling and quietly degrade bge, which is the bug this
    # replaced in a new disguise. None means "unspecified", and each arm then
    # resolves its own default.
    args.pooling = fixed.get("pooling")
    args.batch_size = int(fixed.get("batch_size", 16))
    args.hashed_dim = int(fixed.get("hashed_dim", 1536))
    args.hashed_layers = int(fixed.get("hashed_layers", 28))

    cache = FeatureCache(settings.artifact_dir / "cache")
    questions = [e.question for e in examples]
    deadline = None if args.no_deadline else Deadline.from_env()
    registry = Registry(settings.artifact_dir / "runs")

    # A sweep may vary any axis that changes the FEATURE EXTRACTOR, not just the
    # layer. `arm` picks the model and `pooling` changes how its hidden states
    # are reduced, and both produce different features from the same forward
    # pass settings. Banks are therefore keyed on every extractor-affecting
    # field, built lazily, and reused across layers.
    #
    # Keying on `arm` alone was a bug: a sweep over pooling would have reused
    # one bank for last/mean/max and reported three identical results as though
    # pooling made no difference. Layers are deliberately NOT part of the key,
    # because one bank holds them all.
    EXTRACTOR_AXES = ("arm", "pooling", "model", "batch_size")
    banks: dict[tuple, Any] = {}
    #: extractor identity -> the first EXTRACTOR_AXES key that produced it.
    #: Two different keys mapping to one identity means an axis being swept has
    #: no effect on the features, so those configs are the same computation
    #: wearing two names. That produced eight duplicate arm_pooling records
    #: before it was caught, and it was only noticed because two rows happened
    #: to agree to sixteen decimal places in index.csv.
    identities: dict[str, tuple] = {}

    def bank_for(**config: Any):
        key = tuple(
            str(config.get(name, getattr(args, name, None))) for name in EXTRACTOR_AXES
        )
        if key not in banks:
            import argparse as _argparse

            sub_args = _argparse.Namespace(**vars(args))
            for name in EXTRACTOR_AXES:
                if name in config:
                    setattr(sub_args, name, config[name])
            extractor = _build_extractor(sub_args, settings)
            print(f"  building feature bank for {dict(zip(EXTRACTOR_AXES, key))}")
            print(f"    extractor: {extractor.name}")

            prior = identities.get(extractor.name)
            if prior is not None and prior != key:
                differing = [
                    f"{name}={prior[i]!r} vs {key[i]!r}"
                    for i, name in enumerate(EXTRACTOR_AXES)
                    if prior[i] != key[i]
                ]
                print(f"    !! IGNORED AXIS: this config differs from an earlier "
                      f"one ({', '.join(differing)})")
                print(f"       but builds the SAME extractor ({extractor.name}), so "
                      f"the features are identical.")
                print(f"       These configs are one computation under two names and "
                      f"will produce")
                print(f"       identical metrics. Fix the arm's handling of that "
                      f"axis, or drop it")
                print(f"       from the sweep -- do not report the duplicate rows "
                      f"as separate results.")
            else:
                identities[extractor.name] = key

            banks[key] = build_bank(extractor, questions, cache, show_progress=True)
        return banks[key]

    # Warm the bank the FIRST CONFIGURATION needs, so a failure surfaces before
    # the sweep starts. It must be the first config's values merged over `fixed`,
    # not `fixed` alone: an axis such as `arm` lives in `axes`, so reading only
    # `fixed` falls through to the argparse default ("hashed") and cheerfully
    # builds a 107MB stand-in bank that no configuration will ever read.
    if configs:
        first = {**fixed, **configs[0].as_dict()}
        bank_for(**{k: v for k, v in first.items() if k in EXTRACTOR_AXES})

    def run_fn(seed: int, **config: Any) -> dict[str, Any]:
        merged = {**fixed, **config}
        arm = str(merged.get("arm", args.arm))
        bank = bank_for(**{k: v for k, v in merged.items() if k in EXTRACTOR_AXES})
        out = run_router_experiment(examples, bank, ExperimentSpec(
            arm=arm,
            layer=config.get("layer", -1),
            split=str(config.get("split", "template_disjoint")),
            n_train=config.get("n_train"),
            seed=seed,
            run_gate=bool(config.get("run_gate", False)),
            head=HeadConfig(
                backend=str(config.get("backend", "numpy")),
                lr=float(config.get("lr", 1e-3)),
                weight_decay=float(config.get("weight_decay", 0.01)),
                max_epochs=int(config.get("max_epochs", 200)),
            ),
        ))
        return {k: v for k, v in out.items() if not k.startswith("_")}

    _print_header(f"Sweep: {experiment}  ({len(configs)} configs x {len(seeds)} seeds)")
    if deadline:
        print(deadline.describe())
    result = run_sweep(
        experiment, configs, run_fn, registry=registry, seeds=seeds,
        deadline=deadline, shard=args.shard, n_shards=args.n_shards,
    )
    print()
    print(result.table(args.metric))
    if result.stopped_early:
        print(f"\nSTOPPED EARLY: {result.stop_reason}")
        print(f"completed {len(result.results)} configs; rerun to resume")
    print(f"\nrun records: {registry.root}")
    return 0


# ---------------------------------------------------------------------------
# database and ingestion
# ---------------------------------------------------------------------------


def cmd_db_migrate(args: argparse.Namespace) -> int:
    from chartgen.db.engine import apply_migrations

    _print_header("Migrations")
    result = apply_migrations(require_vector=not args.no_vector)
    for name in result.applied:
        print(f"  applied  {name}")
    for name in result.skipped:
        print(f"  skipped  {name} (pgvector not required)")
    if not result.ok():
        print(f"\nFAILED on {result.failed}:\n{result.error}")
        return 1
    print("\nall migrations applied")
    return 0


def cmd_db_health(args: argparse.Namespace) -> int:
    from chartgen.db.engine import health_check

    _print_header("Database health")
    report = health_check()
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok") else 1


def cmd_ingest(args: argparse.Namespace) -> int:
    from chartgen.ingest.load import ingest

    settings = Settings.load()
    settings.require_sec_user_agent()
    _print_header("Ingestion")
    report = ingest(
        tickers=args.tickers.split(",") if args.tickers else None,
        years=args.years,
        settings=settings,
        skip_text=args.skip_text,
        skip_embeddings=args.skip_embeddings,
        limit_filings=args.limit_filings,
        read_shards=not args.no_shards,
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------


def _build_pipeline(
    settings: Settings,
    offline: bool = False,
    embedder_kind: str | None = None,
    router_kind: str = "auto",
    router_path: str | None = None,
):
    """Wire the compound pipeline.

    ``offline`` selects the stub generation backend. ``embedder_kind`` is a
    *separate* axis and must not be folded back into it, because the two have
    different failure modes:

    A stub generation backend produces obviously fake narration -- harmless and
    visible. A mismatched embedder produces vector search across two unrelated
    embedding spaces, which returns confident, plausible, wrong passages and
    looks exactly like working retrieval. The chunks in the database were
    embedded by one model; the query must be embedded by that same model or the
    nearest-neighbour search is meaningless. Both are 768-dimensional, so the
    dimension check in ``db.engine.health_check`` cannot catch it.

    ``None`` keeps the historical behaviour of following ``offline``, so every
    existing caller is unchanged. Pass ``'bge'`` or ``'hash'`` explicitly when
    the right answer is known -- which it is whenever you know how the chunks
    were embedded.

    ``router_kind`` has the same shape of hazard as the embedder, which is why
    it is also a separate axis rather than a default buried here. This function
    used to fit a TF-IDF control inline. That is a sensible default for a smoke
    test and the wrong arm for anything a person watches: on naturally phrased
    questions the control is the weakest arm measured, 0.6942 free accuracy
    against 0.8392 for the trained one, and 0.6042 on textual questions. A
    misrouted question still returns a chart and narration, so the downgrade is
    invisible in the output. ``auto`` prefers a saved adapter and says loudly
    when it cannot find one; ``saved`` refuses to run without it.
    """
    from chartgen.db.engine import connect_readonly
    from chartgen.db.schema_card import from_connection, static_card
    from chartgen.ingest.embed import build_embedder
    from chartgen.llm.backend import StubBackend, from_settings
    from chartgen.orchestrate.pipeline import Pipeline
    from chartgen.router.saved import build_live_router
    from chartgen.specialists.retrieval_specialist import RetrievalSpecialist
    from chartgen.specialists.sql_specialist import SqlSpecialist

    backend = StubBackend() if offline else from_settings(settings)
    if embedder_kind in (None, "auto"):
        embedder_kind = "hash" if offline else "bge"
    if embedder_kind not in {"bge", "hash"}:
        raise ValueError(f"embedder_kind must be bge|hash|auto, got {embedder_kind!r}")

    router = build_live_router(settings, kind=router_kind, path=router_path)

    def connect():
        return connect_readonly(settings)

    try:
        card = from_connection(connect())
    except Exception:
        card = static_card()

    sql = SqlSpecialist(backend=backend, card=card, connect=connect,
                        row_limit=settings.sql_row_limit)
    embedder = build_embedder(
        embedder_kind,
        **({"dim": settings.embed_dim} if embedder_kind == "hash"
           else {"model_name": settings.embed_model, "device": settings.resolve_device()}),
    )
    retrieval = RetrievalSpecialist(embedder=embedder, connect=connect,
                                    top_k=settings.retrieval_top_k)
    try:
        retrieval.load_tickers()
    except Exception:
        pass

    return Pipeline(
        router=router, backend=backend, sql_specialist=sql,
        retrieval_specialist=retrieval,
        clarify_threshold=settings.clarify_threshold,
    )


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.load()
    pipeline = _build_pipeline(
        settings, offline=args.offline,
        embedder_kind=getattr(args, "embedder", "auto"),
        router_kind=getattr(args, "router", "auto"),
        router_path=getattr(args, "router_path", None),
    )
    answer = pipeline.answer(args.question, force_route=args.route)

    _print_header(args.question)
    print(f"route       {answer.route}  (confidence {answer.confidence:.3f})")
    print(f"probabilities {json.dumps({k: round(v,3) for k,v in answer.probabilities.items()})}")
    if answer.clarifying:
        print(f"\nCLARIFICATION: {answer.clarification}")
        return 0
    if answer.sql:
        print(f"\nSQL\n{answer.sql}")
    print(f"\nrows {len(answer.rows)}, passages {len(answer.passages)}")
    for row in answer.rows[:10]:
        print(f"  {row}")
    if answer.chart:
        print(f"\nchart  mark={answer.chart.mark} x={answer.chart.x} y={answer.chart.y}")
        for warning in answer.chart.warnings:
            print(f"  warning: {warning}")
    if answer.narration:
        print(f"\nnarration\n  {answer.narration.text}")
        if not answer.narration.grounded:
            print(f"  UNGROUNDED FIGURES: {answer.narration.ungrounded_numbers}")
    print(f"\ntrace\n{answer.trace.table()}")
    for error in answer.errors:
        print(f"  error: {error}")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(answer.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        print(f"\nwrote {args.json_out}")
    return 0


def cmd_ablation(args: argparse.Namespace) -> int:
    from chartgen.eval.ablation import run_ablation

    settings = Settings.load()
    settings.ensure_dirs()
    _print_header("Five-configuration ablation")
    report = run_ablation(settings, offline=args.offline, limit=args.limit)
    print(report["table"])
    print(f"\nrun record: {report['run_dir']}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the demo server.

    ``--router`` and ``--embedder`` are forwarded only if ``serve`` accepts
    them, and asking for a non-default value it cannot take is an error rather
    than a silent no-op. A flag that appears in ``--help``, is accepted on the
    command line and then does nothing is how a demo ends up quietly served by
    the TF-IDF control, or querying bge-embedded chunks with hashed vectors.
    Both look like a working system.
    """
    import inspect

    from chartgen.demo.server import serve

    settings = Settings.load()
    kwargs = {"host": args.host, "port": args.port, "offline": args.offline}
    wanted = {
        "router_kind": getattr(args, "router", "auto"),
        "router_path": getattr(args, "router_path", None),
        "embedder_kind": getattr(args, "embedder", "auto"),
        "log_path": getattr(args, "log", None),
    }
    accepted = set(inspect.signature(serve).parameters)
    defaults = {"router_kind": "auto", "router_path": None,
                "embedder_kind": "auto", "log_path": None}
    for key, value in wanted.items():
        if key in accepted:
            kwargs[key] = value
        elif value != defaults[key]:
            print(
                f"serve() does not accept {key}, so --{key.split('_')[0]} "
                f"{value!r} would be ignored. Refusing rather than serving "
                f"with a different configuration than you asked for. Use "
                f"`chartgen ask` for now, or thread {key} through "
                f"chartgen/demo/server.py.",
                file=sys.stderr,
            )
            return 2
    serve(settings, **kwargs)
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chartgen",
        description="Compound NLP system over SEC 10-K filings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_router_args(p: argparse.ArgumentParser) -> None:
        """Which router answers. Shared by ``ask`` and ``serve``."""
        p.add_argument("--router", default="auto",
                       choices=["auto", "saved", "tfidf"],
                       help="auto prefers a trained adapter and warns when "
                            "there is none; saved refuses to run without one, "
                            "which is what a live demo wants; tfidf forces the "
                            "control, which is the weakest arm on natural "
                            "phrasing and is here for comparison only")
        p.add_argument("--router-path", default=None,
                       help="adapter directory; defaults to "
                            "artifacts/demo_router")

    def add_arm_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arm", default="hashed",
                       choices=["decoder", "encoder", "hashed"],
                       help="feature source (default: hashed, needs no weights)")
        p.add_argument("--model", default=None, help="override the model name")
        # Default None, not "last": each arm has a different correct readout, so
        # the default is resolved per arm in ARM_DEFAULT_POOLING. See the note
        # there -- a single shared default silently cripples one of the arms.
        p.add_argument("--pooling", default=None,
                       choices=["last", "mean", "max", "cls"],
                       help="readout (default: per arm -- decoder last, encoder cls)")
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--hashed-dim", type=int, default=1536)
        p.add_argument("--hashed-layers", type=int, default=28)
        p.add_argument("--per-class", type=int, default=200)

    p = sub.add_parser("dataset-build", help="generate the router training set")
    p.add_argument("--per-class", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_dataset_build)

    p = sub.add_parser("dataset-health", help="TF-IDF leakage check")
    p.add_argument("--per-class", type=int, default=200)
    p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(func=cmd_dataset_health)

    p = sub.add_parser("gate", help="convergence gate only")
    add_arm_args(p)
    p.add_argument("--layer", default="-1")
    p.add_argument("-n", type=int, default=50)
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("router-run", help="one router configuration, N seeds")
    add_arm_args(p)
    p.add_argument("--layer", default="-1", help="int, comma-separated ints, or 'mean'")
    p.add_argument("--split", default="template_disjoint",
                   choices=["template_disjoint", "template_disjoint_balanced",
                            "random"])
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--backend", default="numpy", choices=["numpy", "torch"])
    p.set_defaults(func=cmd_router_run)

    p = sub.add_parser("sweep", help="run a sweep from a YAML config")
    p.add_argument("config")
    p.add_argument("--per-class", type=int, default=200)
    p.add_argument("--metric", default="accuracy")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--no-deadline", action="store_true")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("db-migrate", help="apply sql/*.sql")
    p.add_argument("--no-vector", action="store_true",
                   help="skip the pgvector migrations (for a stock server)")
    p.set_defaults(func=cmd_db_migrate)

    p = sub.add_parser("db-health", help="check the database")
    p.set_defaults(func=cmd_db_health)

    p = sub.add_parser("ingest", help="pull filings from SEC EDGAR")
    p.add_argument("--tickers", default=None, help="comma-separated, e.g. AAPL,MSFT")
    p.add_argument("--years", type=int, default=5, help="how many recent 10-Ks per filer")
    p.add_argument("--limit-filings", type=int, default=None)
    p.add_argument("--skip-text", action="store_true")
    p.add_argument("--skip-embeddings", action="store_true")
    p.add_argument("--no-shards", action="store_true",
                   help="read only filings.recent, which is capped; without "
                        "this, older 10-Ks are fetched from submissions shards "
                        "when recent does not satisfy --years")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="one question through the pipeline")
    p.add_argument("question")
    p.add_argument("--route", default=None, choices=["numeric", "textual", "hybrid"],
                   help="bypass the router")
    p.add_argument("--offline", action="store_true",
                   help="stub generation backend; no generation weights needed")
    p.add_argument("--embedder", default="auto", choices=["auto", "bge", "hash"],
                   help="must match the model that embedded the chunks. "
                        "auto follows --offline, which is only right when ingest "
                        "and ask ran the same way")
    p.add_argument("--json-out", default=None)
    _add_router_args(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("ablation", help="five-configuration ablation")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_ablation)

    p = sub.add_parser("serve", help="demo server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--embedder", default="auto", choices=["auto", "bge", "hash"],
                   help="must match the model that embedded the chunks; see "
                        "the note in _build_pipeline")
    p.add_argument("--log", default=None,
                   help="append one JSON line per question to this file: the "
                        "question, route, confidence, SQL, row count, errors, "
                        "narration and per-stage timings. The transcript of a "
                        "session, and a labelled example per line for later")
    _add_router_args(p)
    p.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

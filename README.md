# chartgen

A compound NLP system over SEC 10-K filings. A router classifies each question
as **numeric**, **textual** or **hybrid**, dispatches it to a SQL specialist, a
retrieval specialist, or both, and returns a rendered chart with a written
explanation.

DATA-575, Gonzaga University. Harrison Christophersen.

---

## The architecture, and the one idea in it

One decoder, two jobs.

As a **feature extractor**, its frozen hidden states drive the router. As a
**generator**, it writes the SQL, chooses the chart, narrates the result, and
asks for clarification when the router is unsure. That second role is why a
generative model is required regardless of how routing is done: a classifier can
pick a route, but only a generative model can explain a chart or ask a useful
question.

```
                      ┌──────────────── one decoder ────────────────┐
                      │                                             │
  question ──▶ router (frozen hidden states + linear head)          │
                      │                                             │
            ┌─────────┴─────────┬──────────────┐                    │
            ▼                   ▼              ▼                    │
      numeric              textual          hybrid                  │
            │                   │              │                    │
     SQL specialist      retrieval        both ─┤                   │
     (Postgres)          (pgvector)             │                   │
            └─────────┬─────────┴───────────────┘                   │
                      ▼                                             │
              chart spec ◀─ mark + title ─────────────────────────────┤
                      ▼                                             │
              narration ◀─ grounded explanation ────────────────────┤
                      ▼                                             │
                 answer + pipeline trace                            │
                                                                    │
     low router confidence ──▶ clarifying question ◀────────────────┘
```

The core experiment compares four routing strategies on accuracy, latency and
calibration:

| arm | what it is | trained |
|---|---|---|
| `prompted` | the decoder asked to classify, zero-shot | nothing |
| `decoder` | frozen Qwen2.5-1.5B hidden states + a linear head | the head |
| `encoder` | frozen bge-base embeddings + the same head | the head |
| `tfidf` | TF-IDF + logistic regression | the model |

The fourth arm is the control, and it is the reason the others mean anything.
Read `artifacts/findings/001_dataset_leakage.md` before interpreting any router
number.

---

## Quick start

Nothing below needs a GPU, model weights, or a database.

```bash
make setup                 # venv + core install
source .venv/bin/activate
make test                  # 81 tests
make dataset-health        # the leakage check; read the VERDICT
make gate                  # convergence gate
make router-hashed         # full router experiment, 5 seeds
```

Then the data and the system:

```bash
make env                   # then set CHARTGEN_SEC_USER_AGENT in .env
make db-up && make db-migrate && make db-health
make ingest-small          # 3 filers, 2 years
make serve-offline         # http://127.0.0.1:8000
```

`RUNBOOK.md` has the literal commands for everything, including the GPU node.

---

## What is proven, and what is not

Being explicit about this, because a scaffold that *looks* complete is worse
than one whose gaps are labelled.

**Verified end to end**

- the relational schema, views and read-only role, against live PostgreSQL 16:
  restatement dedup, `NULLS NOT DISTINCT` for instantaneous facts, metric
  priority resolution, and every write form refused to the SQL role
- the full router pipeline: dataset → split → feature cache → convergence gate →
  head → temperature scaling → metrics, over 5 seeds
- the sweep runner: resume, 4-way sharding, deadline stop with results retained
- section extraction against a synthetic 10-K including the table-of-contents trap
- XBRL normalisation including the fiscal-year trap
- the SQL specialist generating, validating and executing against live Postgres
- the chart builder across 8 result shapes, and the narration grounding lint
- the demo server: all routes, all error paths, path-traversal rejected
- 81 tests, every one of them a bug that was actually found

**Written but not executed here** (the container had no GPU, no model weights,
and no outbound access to `huggingface.co` or `data.sec.gov`)

- `DecoderFeatures` / `EncoderFeatures` loading real weights. Pooling and layer
  selection are tested with synthetic tensors; the `transformers` calls around
  them are not.
- the live EDGAR requests. The client is tested against a fake transport
  covering 200/403/404/429 and `Retry-After`; the real endpoints are not called.
- `psycopg` itself. The SQL path was proven through a `psql` subprocess shim
  (`tests/psql_shim.py`) against the real server, so the SQL and schema are
  verified but the driver calls are not.
- pgvector-specific DDL and the vector search. `sql/003_embeddings.sql` is
  isolated for exactly this reason.

**Not built yet**

- the hand-written 150-question test set. This is the long pole and the only
  evaluation that counts. `data/processed/router_test.jsonl` is where it goes;
  the ablation falls back to generated examples and says loudly that it did.
- the prompted arm's measured numbers (needs weights)
- a LoRA fine-tune (stretch goal in the plan)

---

## Layout

```
chartgen/
├── RUNBOOK.md              literal commands, including the node
├── CHECKPOINT.md           what exists, mapped to the submitted plan
├── Makefile                make help
├── docker-compose.yml      Postgres 17 + pgvector
├── sql/                    001 extensions .. 005 roles
├── configs/sweeps/         layer, train size, arm comparison
├── scripts/node/           preflight, launch, one shard per GPU, stop
├── src/chartgen/
│   ├── config.py           settings, stdlib only
│   ├── db/                 engine, schema card, SQL validation
│   ├── ingest/             EDGAR, XBRL, sections, chunking, embedding
│   ├── router/             labels, datagen, splits, features, cache, head, arms, train
│   ├── specialists/        SQL, retrieval
│   ├── orchestrate/        pipeline, chart spec, narration
│   ├── eval/               metrics, calibration, ablation
│   ├── experiment/         registry, seeds, sweep, deadline, results docs
│   └── demo/               stdlib server + single page
├── tests/                  81 tests, plus a pytest-free runner
└── artifacts/              runs, results, findings, cache (gitignored)
```

---

## Design decisions worth knowing

**Features are cached for every layer from one forward pass.** `encode_all_layers`
returns `(n_layers+1, n_questions, hidden)`. The layer sweep slices that array
instead of re-running the model, so 10 layers × 5 training sizes × 5 seeds costs
one GPU pass over 600 questions. This is what makes exhaustive sweeping
affordable.

**The head has two backends.** `numpy` is a reference implementation, `torch` is
the production path, and they are checked against each other. The reference means
the entire router experiment, including the convergence gate, runs on a laptop
before any node time is booked.

**Generated SQL is constrained in four places.** A role with SELECT only,
`default_transaction_read_only`, a `statement_timeout`, and a Python validator.
The validator is the weakest of the four and is treated that way: its job is a
clear error message, not security.

**The model picks the chart's mark; code builds the spec.** An LLM emitting whole
Vega-Lite documents fails on missing `$schema`, encodings pointing at absent
columns, and trailing commas, each costing a retry. The useful judgement is small
— time series or comparison — so the model makes that call and the builder
guarantees validity. An incompatible suggestion is overridden: a line across
companies is a false claim about the data, not a style choice.

**Narration figures are computed, not generated.** The prompt carries first,
last, change, peak and spread, derived in Python. A lint then flags figures in
the output that are not in the input. For a categorical x the summary reports a
*ranking* rather than a trend, because "revenue fell 73% from Apple to NVIDIA"
would be arithmetically correct, fully grounded, and describe something that does
not exist.

**Five seeds, reported with a t-interval.** Contrastive accuracy varies by ±0.15
across seeds on a template-disjoint split, because which templates get held out
dominates. Single-seed comparisons between arms are noise. Close arms use the
paired comparison in `experiment/seeds.py`, which removes the shared
seed variance that marginal means bury a real difference under.

---

## Sources

- [EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) — endpoints, User-Agent policy, 10 req/s
- [pgvector](https://pgvector.app/docs/) — HNSW parameters, operators, iterative scan
- [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) — CLS pooling, L2 normalisation, 512 tokens, instruction optional in v1.5
- [transformers model outputs](https://huggingface.co/docs/transformers/en/main_classes/output) — `hidden_states` is `num_layers + 1`, index 0 is the embedding output

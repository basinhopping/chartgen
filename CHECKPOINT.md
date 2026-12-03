# Checkpoint 1

Built 2026-11-01. Maps what exists to the plan submitted on 2026-10-29.

The first checkpoint asked for very little. This is well ahead of it, so the
useful content here is not "what got done" but **the two findings that change
the plan** and **what to do with the node in the morning**.

---

## Two findings

### 1. The random split makes every router arm look perfect

Full write-up: `artifacts/findings/001_dataset_leakage.md`. Reproduce with
`make dataset-health`.

TF-IDF with no weights and no GPU scores **0.997** on a random split of the
templated training set, and **0.791** when whole templates are held out
(**0.634** on the contrastive subset).

Had the router experiment been run on a random split, all three arms would have
landed between 0.98 and 1.00 and the write-up would have concluded that frozen
decoder hidden states classify as well as a purpose-built encoder. That
conclusion would have been unfalsifiable rather than supported: at ceiling every
method ties.

**What changed in the plan**

- `template_disjoint` is the default split until the hand-written test set exists
- contrastive accuracy is reported next to overall accuracy for every arm
- TF-IDF is a row in the main results table, not a footnote. Any arm that fails
  to beat 0.791 / 0.634 has not earned its compute.
- five seeds minimum: contrastive variance is ±0.155, so single-seed comparisons
  between arms cannot distinguish anything

### 2. Temperature scaling will be unstable on a 150-question test set

Across seeds, the fitted temperature ranged **0.29 to 1.64** on a 149-example
dev split. Temperature scaling needs a few hundred examples to be stable, and
the planned test set is 150.

The clarification threshold depends on calibration being meaningful, so this
matters. Two options, worth deciding before the ablation:

- fit temperature on a dev split carved from the *training* data (hundreds of
  examples, stable) and apply it unchanged to the test set
- report uncalibrated ECE on the test set and state the limitation

The first is better and is what the code does by default. Worth a sentence in
the write-up either way.

---

## Plan section by section

### Training data gathering and preparation

| plan | state |
|---|---|
| XBRL numeric via `data.sec.gov` | `ingest/edgar.py`, `ingest/xbrl.py`. Client tested against a fake transport for 200/403/404/429 and `Retry-After`. Not called live from here. |
| Item 1A + Item 7 from the same filings | `ingest/sections.py`. Longest-span heuristic defeats the table-of-contents trap; incorporation-by-reference reported as a miss rather than stored. |
| Postgres, 512-token chunks, 64 overlap, pgvector | `sql/*.sql`, `ingest/chunking.py`. Schema verified against live PostgreSQL 16. |
| ~600 templated training examples | `make dataset` → 600, balanced, 73 templates, all unique, deterministic. |
| ~150 hand-written test queries | **Not built. The long pole.** Goes in `data/processed/router_test.jsonl`. |

Two things in the schema are worth knowing because both failures are silent:

- `facts_natural_key` uses `UNIQUE NULLS NOT DISTINCT`. Instantaneous facts have
  `period_start IS NULL`, and with default NULL handling the same balance-sheet
  fact is insertable repeatedly.
- fiscal year is derived from the fact's own period, not from the payload's `fy`.
  A FY2024 10-K restates FY2023 and FY2022 and tags every restated row
  `fy: 2024`; trusting it collapses three years onto one with every figure
  individually correct.

### Model design and testing

| plan | state |
|---|---|
| prompted decoder, zero-shot | `router/arms.py::PromptedArm`. Needs weights; not measured. |
| frozen decoder hidden states + linear head | `router/features.py`, `router/head.py`. Pooling and layer selection verified with synthetic tensors. |
| bge-base encoder comparison | same path, `EncoderFeatures`. |
| layer selection as a variable | `encode_all_layers` returns all layers from one pass; the sweep slices. |
| 50-example convergence gate, regularisation off | `router/train.py::convergence_gate`, and it is a **precondition**, not a separate script. Verified to pass on separable features (accuracy 1.0000, loss 1.1e-5) and to fail on degenerate ones with a diagnostic listing what to check. |

Added beyond the plan: the **TF-IDF control arm**, which produced finding 1.

### Training

| plan | state |
|---|---|
| head only; decoder frozen; states cached once | `router/cache.py`. Cache key covers the extractor config and a hash of the exact question list in order, so a bank built for one dataset cannot be served to another. |
| AdamW, lr 1e-3, batch 32, early stopping on dev macro-F1 | `router/head.py`. Two backends, numpy and torch, checked against each other. |
| layer sweep | `configs/sweeps/layer_sweep.yaml` |
| training-set-size sweep | `configs/sweeps/trainsize_sweep.yaml` |
| H100 cluster, one session per GPU, morning cutoff | `scripts/node/`: preflight, launch, one shard per GPU, stop. Deadline is 08:00 weekdays / 10:00 weekends Pacific, resolved once per batch so all four workers agree, checked at run boundaries so nothing is killed mid-write, with a shell watchdog as backstop and an EXIT trap that confirms no process is left on a GPU. |

### Testing and metrics

| plan | state |
|---|---|
| accuracy, macro-F1 | `eval/metrics.py`, verified against sklearn on 300 non-degenerate trials (exact agreement) |
| p50/p95 latency per stage | `orchestrate/pipeline.py::latency_summary` |
| ECE + reliability diagram | `eval/calibration.py`. Temperature scaling recovered a known T of 3.0 as 3.12 and cut held-out ECE from 0.190 to 0.019 without changing accuracy. |
| five-configuration ablation incl. oracle | `eval/ablation.py`. Prints a diagnosis separating routing error from specialist error. |
| stated limitation: no held-out domain split | carried in the ablation report |

The metrics module uses a zero-division convention that **differs from sklearn's
default on purpose**: a class with support that is never predicted scores
precision 0.0, not 1.0. sklearn's `zero_division=1.0` would inflate macro
precision for exactly the failure most likely here, a router that never predicts
HYBRID.

### Presentation

| plan | state |
|---|---|
| live demo, pipeline trace with per-stage latency | `demo/`, stdlib server, all routes and error paths tested |
| chart + written explanation side by side | yes |
| clarification turn visible | yes, and it is a first-class outcome rather than an error |
| recorded backup, timeout, graceful failure | server returns JSON errors and logs traces to the console, never to the screen. Recording is a manual step: `RUNBOOK.md` §6. |
| six slides | not started; week of Nov 30 per the plan |

---

## Tomorrow morning on the node

In order. Full commands in `RUNBOOK.md` §2 and §3.

1. **`make preflight`.** Checks for another user on the GPUs, torch unable to
   *allocate* (not just `is_available`, which has lied on this node), low disk,
   and the deadline. Do not launch if it fails.
2. **`make gate --arm decoder`.** One real forward pass through Qwen2.5-1.5B.
   This is the first thing that has never run, so run it alone. If the gate
   fails, the message lists what to check in order.
3. **`make launch CONFIG=configs/sweeps/layer_sweep.yaml`.** Four shards, one
   per GPU, stopping at the cutoff. Costs one forward pass over 600 questions
   for all 10 layers.
4. In the morning, `make status`, then `rsync` the artifacts back
   (`RUNBOOK.md` §4).

Then, before anything else is swept: **write the 150-question test set.** Every
number from the fallback is labelled as measuring the harness rather than the
system, and it should stay that way.

---

## Honest gaps

- the hand-written test set does not exist
- nothing has run against real model weights
- live EDGAR and pgvector calls are written from the official specs, not executed
- `psycopg` is unexercised; the SQL was proven through a `psql` shim instead
- the arm-comparison sweep needs one forward pass per arm, not one in total, so
  it is slower than the layer sweep
- no slides

## Where to look

- `artifacts/findings/001_dataset_leakage.md` — the finding that changed the method
- `RUNBOOK.md` — every command, with what you should see
- `tests/test_regressions.py` — the list of things that have actually gone wrong
- `make help`

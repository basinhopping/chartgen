# Scaling up: the three runs, what they cost, and the order to do them in

Written 2026-11-09. Everything described here is implemented and tested except
where it says otherwise, and the exceptions are named rather than glossed.

---

## The constraint that shapes this document

The sandbox this code was written in **has no network**: DNS fails for pypi,
huggingface and github. numpy, scipy and sklearn are available; torch,
transformers and peft are not installable. So **no line of training code has
been executed.**

The response was to make that untested surface as small as possible rather than
to ship unverified code and hope:

| component | how it is verified |
|---|---|
| config validation, label mapping, text preparation | 33 tests, local |
| the convergence gate, both failure modes | 33 tests, local |
| protocol conformance, probability guarantees | 33 tests, local |
| sweep grid, up-front validation | 33 tests, local |
| **transformers and peft behaving as documented** | **`scripts/finetune_smoke.py`, 60s on the node** |

Training sits behind a `ClassifierTrainer` protocol with a real implementation
and a torch-free fake that the suite drives. The smoke script exists because
three specific assumptions are load-bearing and each fails by producing
plausible wrongness rather than an error. **Run it before any sweep.** It also
*measures* one epoch and extrapolates the sweep duration, so the numbers below
stop being my estimates.

---

## Order

Do them in this order, and the reason is not politeness about effort:

1. **Pre-commit a decoder layer** (minutes, no new code). `depth_decoder` has
   already finished on the generated corpus. Reading its curve and then
   evaluating that one layer on the hand-written set converts findings/008's
   exploratory +0.1578 into an out-of-sample number. **Everything in 008 is
   provisional until this is done**, and it is the cheapest item here.
2. **The fine-tune smoke test** (60 seconds). Gates item 4.
3. **The bigger corpus** (~2 hours, mostly unattended). Both blockers are fixed
   and tested. Improves retrieval and the demo, and will surface more
   extraction failures at a scale where they can be characterised.
4. **The fine-tune sweep** (5 hours, overnight). The headline run.
5. **Real narration** (needs ~20 GB freed first). Demo quality and a latency
   table with real generation.

---

## 1. Pre-commit a layer. Minutes.

```bash
python scripts/compare.py depth_decoder
# pick the layer that curve favours, then:
python scripts/handwritten_probe.py --arms tfidf,decoder --layer <L> --seeds 25 --gpu 3
```

The layer is chosen on the **generated** corpus and evaluated on the
**hand-written** set, so there is no selection effect to correct. This is the
number for the write-up. The exploratory sweep found a broad plateau at layers
13–16, so expect the generated curve to agree; if it does not, that disagreement
is itself worth a paragraph.

---

## 2. Fine-tune smoke test. 60 seconds.

```bash
pip install -e '.[models]' -e '.[finetune]'
python scripts/finetune_smoke.py --gpu 3
```

Checks the three things the test suite cannot reach:

1. **Qwen has no pad token.** It must be set on the tokenizer *and* on
   `model.config.pad_token_id`. Sequence classification on a decoder finds the
   last real token by scanning for the pad id.
2. **Padding must be on the right.** `Qwen2ForSequenceClassification` reads the
   last non-pad position; left-padding makes it read a pad token, giving a model
   with a healthy-looking loss curve that classifies on nothing.
3. **LoRA must leave the classification head trainable.** `get_peft_model`
   freezes the base model, and whether `score` survives depends on
   `task_type=SEQ_CLS` being honoured. If it does not, the head stays randomly
   initialised and the entire sweep reports chance.

It also verifies the label order is pinned to `LABEL_ORDER`, runs a real tiny
fine-tune, checks the convergence gate fires, and prints measured seconds per
epoch with the sweep extrapolation.

**If anything fails, do not start a sweep.** The script says so.

---

## 3. The bigger corpus. ~2 hours.

```bash
pg_ctl -D $HOME/pgdata -l $HOME/pgdata/server.log start
CUDA_VISIBLE_DEVICES=3 python -m chartgen.cli ingest --years 5 \
  --tickers AAPL,MSFT,NVDA,GOOGL,AMZN,META,AVGO,ORCL,CRM,AMD,INTC,CSCO,ADBE,QCOM,TXN,NFLX \
  2>&1 | tee artifacts/logs/ingest-wide.log
```

Then widen the ticker list as far as you want. Two things were fixed tonight to
make this worth doing:

**Intel-style filings now extract.** Some registrants organise the body by topic
and keep a cross-reference index at the back mapping item numbers to page
ranges. All 23 `Item N` matches in Intel's 575,000-character filing sit in the
final 2,000 characters. A title-anchored candidate source now handles it,
reusing the existing two-tier span selection unchanged, and it is only reachable
when the Item-anchored path yields nothing — so **none of the 44 filings that
already succeed can be affected**, which is asserted directly.

**Five years actually means five.** `filings.recent` is capped, which is why
Apple returned 3 when asked for 5. Shards are now read, newest first, **only
when `recent` has not already satisfied the limit** — so asking for 3 still
costs zero extra requests.

### Cost

| quantity | estimate | basis |
|---|---|---|
| 16 filers × 5 years | ~75 filings, ~12 min | measured: 47 filings took ~6 min |
| 100 filers × 5 years | ~500 filings, **1.5–2 h** | scaled, embedding-bound |
| database growth | ~200 MB at 500 filings | ~21,000 chunks × (2 KB text + 3 KB vector) + index |
| SEC requests | ~700 at 8/s | request time is negligible; downloads dominate |

**Disk is not the constraint for this one.** Run `psql -c "select count(*) from
chunks"` after, and if the real chunk count differs much from ~2,000 at 47
filings, rescale.

### What to read in the output

- `sections.parsers` — any count under `regex_fallback` means degraded text.
- `sections.item1a.methods` — `title_anchored_clean` counts are the Intel-style
  filings the new path rescued.
- `filing_sources` — how much history came from shards rather than `recent`.
- `n_errors` and the four distinguishable miss reasons.

---

## 4. The fine-tune sweep. ~5 hours.

The arm is wired into the hand-written probe, so it inherits the paired
comparisons, the design assertions and the reporting:

```bash
# single config, 25 seeds, against the control
python scripts/handwritten_probe.py --arms tfidf,finetune --seeds 25 --gpu 3 \
  --ft-mode lora --ft-rank 16 --ft-lr 2e-4 --ft-epochs 3

# the findings/008 question: does the mid-stack optimum survive adaptation?
python scripts/handwritten_probe.py --arms tfidf,finetune --layers 11,15,19,28 \
  --seeds 25 --gpu 3
```

`--layers` maps onto `n_layers`, which truncates the backbone, so it means the
same thing for this arm as for the frozen ones: how deep a stack is being read.
**`--layers all` is refused** for this arm, because every layer is a separate
training run rather than a free slice of a cached bank — 29× the cost, which is
exactly the kind of thing that should be a guardrail rather than a footnote.

### Why this comparison is clean

`AutoModelForSequenceClassification` puts a linear head on the last token's
hidden state, which is precisely what `FeatureHeadArm` does with
`pooling="last"`. So **the only difference between the two arms is whether the
backbone adapts** — not the readout position, not the head shape, not the
pooling, and not the input, since the question is passed verbatim with no
instruction prefix. That makes the difference interpretable instead of a bundle
of confounds.

### Cost, and the detail that matters

| sweep | runs | estimate |
|---|---|---|
| 1 config × 25 seeds × 3 epochs | 25 | ~20 min |
| 8 configs × 25 seeds × 3 epochs | 200 | **~5 h** |
| 18 configs × 25 seeds × 3 epochs | 450 | ~11 h, too long for one night |

The smoke test replaces these with measured numbers.

**Do not keep adapters per run.** 450 runs × ~35 MB is 15 GB of checkpoints for
nothing; `keep_adapter` defaults to False for that reason. Keep the metrics,
keep one adapter deliberately.

**The convergence gate raises by default.** A sweep must not accumulate rows
from runs that did not learn, because 200 rows of chance accuracy look like a
finding about the model rather than a typo in the learning rate. Two independent
checks, because they fail for different reasons: a loss that never drops is an
optimiser problem, a loss that drops while dev accuracy stays at chance is a
generalisation problem. `--ft-allow-nonconvergence` records them instead, for
deliberately exploring configs you expect to fail.

A learning rate above 1.0 is rejected at construction, before a GPU is claimed.

### Suggested 8-config grid

| axis | values | why |
|---|---|---|
| `--ft-rank` | 8, 16, 32 | alpha tracks rank automatically, so rank moves one thing |
| `--ft-lr` | 1e-4, 2e-4 | the usual LoRA range |
| `--ft-epochs` | 3, 6 | 450 training examples is small; overfitting is the risk |

Run `head_only` once as a floor: it trains the classification head on a frozen
backbone, which is the closest possible thing to `FeatureHeadArm` and should
roughly reproduce it. **If it does not, something is wrong with this arm rather
than interesting about fine-tuning**, and that is worth knowing before reading
the LoRA numbers.

---

## 5. Real narration. Needs disk freed first.

| model | disk | VRAM to serve |
|---|---|---|
| Qwen2.5-1.5B-Instruct | ~3.1 GB | ~5 GB |
| Qwen2.5-3B-Instruct | ~6.2 GB | ~9 GB |
| **Qwen2.5-7B-Instruct** | **~15.2 GB** | ~20 GB |
| Qwen2.5-14B-Instruct | ~29.5 GB | ~35 GB |

Verified against the official repo: four safetensors shards summing to 15.2 GB,
and 7.62B params × 2 bytes = 15.24 GB, so the others follow from parameter
counts. The H100 NVL has 94 GB, so **VRAM is never the constraint. Disk is.**
Preflight showed 16 G free with the HF cache at 3.3 GB, so the 7B needs ~20 GB
freed for headroom.

```bash
sed -i 's|^CHARTGEN_GEN_MODEL=.*|CHARTGEN_GEN_MODEL=Qwen/Qwen2.5-7B-Instruct|' .env
CUDA_VISIBLE_DEVICES=3 python -m chartgen.cli ask \
  "Show Apple's revenue trend and explain what management attributed it to" \
  --embedder bge
CUDA_VISIBLE_DEVICES=3 python -m chartgen.cli ablation
```

Generation for the five-configuration ablation over 150 questions is ~195,000
tokens: **1–1.5 hours unbatched**, 15 minutes batched. `TransformersBackend`
generates one at a time, so expect the slower figure unless it is batched first.

The grounding lint matters more here than with the stub, because a real model
*can* invent figures. That lint was wrong until tonight — it flagged about half
of all correct narrations — so the first real-narration run is also the first
honest test of it.

---

## What is still not addressed

- **The 150 hand-written questions.** Still the scientific bottleneck, still
  needs no GPU, and none of the above fixes it. 36 exist. The router is trained
  on synthetic questions whose labels leak through phrasing, and every result
  rests on that.
- **Retrieval has no relevance labels.** The probe measures discrimination and
  preamble bias, both of which are label-free. Precision is not computable.
- **The prompted arm.** Never run. Use Qwen2.5-1.5B-Instruct so it shares
  weights with the feature extractor, which tests "one decoder, two roles"
  directly rather than confounding capability with method.
- **Retrieval's 11.7-second first call.** The bge model loads per process.

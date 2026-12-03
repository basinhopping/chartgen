# Changelog

Every change to this repo, why it was made, and whether it invalidates existing
results. Newest first.

The "invalidates" column is the one that matters. A change that alters a number
without saying so turns `artifacts/runs/` from a record into a pile of
incomparable rows, so anything that touches the data, the split, the features or
the head says here whether old records remain comparable.

---

## 2026-11-09 (evening)

First session in which any part of the pipeline downstream of the router ran
against real SEC data. Everything below was found by running it, not by reading
it.

### CRITICAL FIX: lxml never ran on a real filing -- **affects all stored text**

`ingest/sections.py:html_to_text` decoded filing bytes to `str` and then handed
the `str` to `lxml.html.fromstring`, which raises

    ValueError: Unicode strings with encoding declaration are not supported

for any string carrying an XML encoding declaration. **Every iXBRL filing opens
with one.** A bare `except Exception` caught it and fell through to the regex
fallback, silently, on every real filing, always.

Consequences of running on the fallback:

- **Entities are never decoded.** The tell was `&#160;&#160;&#160;&#160;Risk
  Factors` surviving into the extracted section on Apple's FY2026 10-K. That
  noise would have been chunked, embedded and shown to the reader in retrieved
  passages.
- **The block-boundary treatment never executed.** The whole reason the lxml
  path exists is to stop `text_content()` gluing `Risk Factors` to
  `Our business` across element boundaries, which makes both words
  unretrievable. That code had never run on real input.

It was invisible because the fallback *works*: it produced a plausible
88,505-character Risk Factors section, cleared `MIN_SECTION_CHARS`, and the
ingest report said success.

Fixed by giving lxml bytes. `flatten_html()` now returns
`(text, parser, error)`; the fallback calls `html.unescape` as well, so even
when it does fire it no longer reintroduces entity noise. `extract_sections`
reports `parser` and `parser_error`, and `section_report` aggregates
`parsers` and `parser_errors`, so a fallback is now visible in the ingestion
report rather than silent. `html_to_text` remains as a thin wrapper.

**Invalidates:** no stored results, because no text had ever been ingested. If
any had been, every chunk and every embedding would have needed rebuilding.

**The general lesson, and it is the second time this session:** a bare
`except Exception` that substitutes a degraded path converts a hard failure into
a silent one. The fallback is still correct to have; what was wrong was not
recording that it fired.

### Fixed: section extraction could capture the table of contents

`extract_section` chose the longest candidate span. That is safe only while the
contents page also supplies a nearby end marker. When a filer's contents table
lists `Item 1A` but not `Item 1B`/`1C`/`2` -- which happens, because some
contents pages number only the items the filer considers material -- the nearest
end marker after the contents entry is the *body's* `Item 1B`. The resulting
span runs from the contents page, through Item 1 (Business), through all of
Item 1A, and is therefore **longer than the correct span**. Longest-span picks
it, it clears the length threshold, and Risk Factors silently begins with the
contents table and the entire Business section.

Reproduced on a synthetic filing: 43,914 characters against the correct 36,611.

The fix scores candidates in two tiers: prefer the longest span containing no
heading for a *different* item; fall back to the longest overall and record
`method='longest_span_fallback'` plus the offending item numbers. The two tiers
matter because filings print the item heading as a running page header, so a
rule phrased as "reject any span containing another Item 1A" truncates a correct
section to its final fragment. Both failure directions are pinned by fixtures.

On Apple's FY2026 10-K the guard did **not** change the answer: 88,505 either
way, because Apple's contents page does number its end markers. Recorded as a
null result rather than presented as a save.

**Invalidates:** nothing stored.

### Fixed: `_build_pipeline` tied the embedder to the LLM backend

One `offline` flag selected both the stub generation backend and the hash
embedder. So ingesting with bge and then asking with `--offline` embedded the
query with the hash stand-in and ran nearest-neighbour search across two
unrelated embedding spaces. Both are 768-dimensional, so the `embedding_dim`
check in `db.engine.health_check` cannot see it, and the result is not an error:
it is a confident ranking of the wrong passages.

`_build_pipeline(settings, offline=, embedder_kind=)` are now separate axes;
`embedder_kind=None|'auto'` preserves the old behaviour so no caller changed.
`chartgen ask` gained `--embedder {auto,bge,hash}`.

**Invalidates:** nothing stored. Would have invalidated every retrieval result
had any been produced.

### Added: `scripts/smoke_e2e.py`

Twelve staged checks from settings to full pipeline, each PASS/FAIL/WARN/SKIP,
continuing past failures so one run produces a map rather than a verdict. Reads
are separated from writes so a schema problem cannot mask a parsing problem.
Defaults to the hash embedder and the stub backend so it runs with no GPU;
`--real-embeddings` and `--real-llm` opt in, and `--gpu` pins
`CUDA_VISIBLE_DEVICES` before torch is imported because `resolve_device` refuses
to choose among four GPUs.

Both bugs above were found by its first run.

### Added: tests for the ingestion run itself

`ingest()` orchestrates the entire real-data path and had **no test at all**.
Now 17, against a fake SEC transport and a statement-recording fake connection,
so assertions read what would have been written rather than a row count. The
one worth naming guards the fact filter: facts are kept only when their source
accession is one of the recorded filings, so a disagreement between the filing
list and companyfacts drops every numeric row while the report still looks
clean.

### Added: hand-written routing questions and `scripts/handwritten_probe.py`

36 questions, 3 labels x 2 phrasings, 6 per cell, in
`src/chartgen/router/handwritten.py`. See `artifacts/findings/006`. Headline:
TF-IDF scores 0.9222 on template-phrased questions and 0.6556 on freely-phrased
ones, gap +0.2667, 95% CI [+0.2189, +0.3144], 25/25 seeds, and the system
clarifies rather than answering on 83% of the free half.

The probe refuses to run if the question design is unbalanced, prints the
sign-test p-value floor (`2/2**decided`, so 0.0625 at five seeds) so a
lopsided-but-not-significant result is not misread, and always includes the
TF-IDF control, inserting it if the caller leaves it out.

**Invalidates:** nothing. New measurement on a new, hand-written question set;
the generated corpus fingerprint is unchanged at `4e36948173c4`.

### Added: a fine-tuned decoder as a fourth router arm

`src/chartgen/router/finetune.py`, `scripts/finetune_smoke.py`, and
`--arms finetune` on the hand-written probe. Answers the question a reader asks
first and that nothing in findings 002-008 addresses: what if you just
fine-tuned it?

`AutoModelForSequenceClassification` puts a linear head on the last token's
hidden state, which is exactly what `FeatureHeadArm` does with
`pooling="last"`. **So the only difference between the two arms is whether the
backbone adapts** -- not the readout position, head shape, pooling, or input,
since the question is passed verbatim with no instruction prefix. That keeps the
difference interpretable.

`n_layers` truncates the backbone, which makes `--layers` mean the same thing
here as for the frozen arms and turns findings/008 into a testable question:
the frozen optimum is mid-stack, and whether that survives adaptation is
unknown. `--layers all` is **refused** for this arm, because every layer is a
separate training run rather than a free slice of a cached bank.

**Written without ever executing it.** The sandbox has no network, so torch,
transformers and peft are not installable. Training therefore sits behind a
`ClassifierTrainer` protocol with a torch-free fake that the suite drives: 33
tests cover config validation, label mapping and its pinned order, text
preparation, the convergence gate's two distinct failure modes, protocol
conformance, probability shape and normalisation, and the sweep grid's up-front
validation. What remains unverified is whether transformers and peft behave as
documented, which is what `finetune_smoke.py` settles in 60 seconds: pad token
on both the tokenizer and the model config, right-side padding, and whether
`get_peft_model` leaves the classification head trainable. Each of those three
fails by producing plausible wrongness rather than an error.

The convergence gate **raises by default**, because a sweep must not accumulate
rows from runs that did not learn: 200 rows of chance accuracy look like a
finding about the model rather than a typo in the learning rate. A learning rate
above 1.0 is rejected at construction, before a GPU is claimed. Adapters are not
kept per run, since 450 runs x 35 MB is 15 GB of checkpoints for nothing.

**Invalidates:** nothing. New arm, no existing record touched.

### Fixed: Intel-style filings with no Item headings in the body

Diagnosed earlier tonight, now fixed. A second source of span candidates -- a
section's own bare title for starts, every *other* section's title for ends --
feeds the **same** two-tier selection that already existed. No new selection
rule was needed, because the three shapes separate on their own: a contents row
carries the next title on the same line and never matches; a running page header
matches but sits after the real start and yields a shorter span; the body
heading wins on length.

Tested against a fixture built from the real offsets. Extracts 23,529 characters
from the correct start with **all 160 risk paragraphs** captured, no Business
prose, and no back-index leakage.

**The safety property is the point:** the title path is only reachable when the
Item-anchored path yields nothing usable, so none of the 44 filings that
currently succeed can be affected. Asserted directly -- a conventional filing
must still report `longest_clean_span` with unchanged offsets.

Miss reasons now distinguish **four** causes rather than one generic message,
which is what makes a failure rate at 100 filers actionable.

12 tests.

### Fixed: five years of filings meant three

`filings.recent` is capped, so Apple returned 3 when the smoke test asked for 5
and reported `older_filing_shards_not_read: 1`. The diagnostic noticed; nothing
acted on it.

`all_filings` reads shards newest-first, **only when `recent` has not already
satisfied the limit**, so asking for 3 still costs zero extra requests -- which
is asserted, because one needless rate-limited request per filer across 100
filers is the difference between a polite client and an impolite one. Each
filing records its source, a failing shard is reported rather than fatal, and
duplicate accessions across sources are dropped. `--no-shards` reverts.

Why it did not bite earlier: each 10-K restates two prior years of
income-statement figures, so three filings still gave six fiscal years of
*facts*. The gap was only ever in the **text**.

14 tests.

### Added: `PLAN_scale_up.md`

The three scale-up runs with measured-or-derived costs, the order to do them in,
and what is still not addressed. Model disk sizes verified against the official
repo rather than recalled.

### Fixed: a question naming a company retrieved a different company's filing

`infer_filters` matched uppercase ticker symbols only. Its company-name branch
was a `pass` under a comment describing what it should do, while the docstring
claimed "an exact ticker match **or a recognised company name**". Real questions
say "Apple", not "AAPL", so the filter never fired and the vector search ran
across all 16 filers.

Found by the first retrieval probe against a multi-company corpus:

| question | top 3 returned |
|---|---|
| How does Amazon describe labour relations? | NFLX, NFLX, NFLX (about AWS) |
| How does Intel describe manufacturing capacity? | AVGO, AVGO, QCOM |
| What does Cisco say about tariffs? | QCOM, QCOM, QCOM |

Plausible text, wrong registrant, no error. **It was unfindable with a
single-company corpus**, because an unfiltered search then returns that company
anyway: the smoke test passed and the demo looked right.

`build_company_index` derives match phrases from the corpus's own
`companies.name`, so it covers exactly what is ingested. Strips legal suffixes
("Apple Inc." to "apple"), handles `.com` and trailing descriptors
("Amazon.com" to "amazon", "Meta Platforms" to "meta"), and carries two aliases
absent from the legal names (google, facebook). Deliberately does **not**
shorten where the remainder is ambiguous: "Texas Instruments" never becomes
"texas", "Advanced Micro Devices" never becomes "advanced". Matching is
word-boundary, so "Meta" does not match "metadata". 16 tests.

**The second half of the fix is the point.** Filtering to a company with no
chunks now returns nothing rather than another company's prose. Intel has zero
chunks, so Intel questions are now empty, which is honest and also surfaces the
extraction failure at query time.

Re-running the probe confirmed it: 9 of 10 questions return passages (Intel is
the empty one), every company-naming question carries a ticker filter, and the
only overlapping pair is the two *Microsoft* questions at 0.067, which is
correct behaviour rather than a failure.

**Invalidates:** nothing stored. No retrieval result had been recorded.

### Measured: retrieval discrimination, for the first time

`scripts/retrieval_probe.py`. Retrieval had **no evaluation of any kind**:
`eval/metrics.py` is router classification, `eval/ablation.py` toggles retrieval
on and off without asking whether what returns is relevant.

Mean pairwise Jaccard overlap of the top-8 across ten unrelated questions:
**0.0000** before the company fix, 0.0019 after. No chunk served more than one
question. Chunk 0 of a section led 1 of 10 queries, 12.5% of slots.

This **refuted** the hypothesis it was written to test. The Microsoft answer's
top hit was Item 1A's generic preamble, which suggested the boilerplate might
lead every risk query. It does not. Neither metric needs relevance labels, which
is why they were worth having before a labelled set exists.

### Diagnosed, not fixed: Intel's section extraction

`scripts/diagnose_sections.py --ticker INTC`. Cause confirmed, and it is the
hypothesis the script was built to test:

**Intel's 10-K uses a cross-reference index instead of conventional Item
headings.** All 23 `Item N` matches in a 575,183-character document sit between
offsets 571,520 and 573,260 -- a table at the very back mapping item numbers to
page ranges ("Item 1A. Risk Factors Pages 37-51"). The body organises itself by
topic, with "Risk Factors" as a bare running header: 18 occurrences of the
title, **17 of them with no Item prefix**. The real section begins at offset
230,877 with "Risk Factors The following summarizes what we believe to be the
material factors...".

So the only Item-anchored span available is the 25-character index row, which is
why every Intel section reports "heading found but span below minimum length".

**The fix, designed and deliberately not implemented tonight:** add a
title-anchored start pattern, gated to fire only when the Item-anchored
extraction yields nothing usable, reusing the existing clean-span selection so
the 17 running-header repeats do not truncate it. The hard part is the *end*
marker, since Intel's body has no "Item 1B" to stop at. Not attempted at 21:48
with a check-in the next morning, because it changes the extraction path for all
47 filings and the current hit rate is 0.9362 with Intel the only failure.

### CORRECTION: the decoder was read at the wrong layer -- **amends findings/007**

`artifacts/findings/008`. Swept every layer of both trained arms on the
hand-written set, 25 seeds. **The decoder's final layer ranks 24th of its 29.**

| decoder layer | numeric/free | free overall | vs TF-IDF |
|---|---|---|---|
| 14 | 0.700 | **0.8133** | **+0.1578** |
| 15 | **0.820** | 0.8044 | +0.1489 |
| 28 (used in 007) | 0.373 | 0.5778 | -0.0778 |

So findings/007's decoder conclusion is wrong as stated: the decoder does not
lose to a bag of words, and "no arm dominates" compared one arm at its best
layer against another at its worst. The encoder's final layer genuinely is its
best (12 of 13), and that asymmetry is the mechanism: bge is trained to emit a
sentence representation at its output, while Qwen's output layer is trained to
predict the next token, so its representation quality peaks mid-stack.

007 carries a correction banner; its findings 3 and 4 are unaffected, since
neither depends on the layer. 006 is untouched and is now *better* supported:
the frame-minus-free gap holds at every one of the 42 layers measured.

**The best layer was chosen post hoc**, so +0.1578 is a maximum over 29
correlated tests and is optimistic. Recorded as such in 008. The negative claim
needs no correction. The fix is already running: `depth_decoder` in tonight's
batch sweeps all 29 layers on the *generated* corpus, so the layer can be
pre-committed from one dataset and evaluated on the other.

**Invalidates:** no stored record, and the corpus fingerprint is unchanged. What
changes is which layer anyone should want to read, which makes findings 002
through 005 worth re-reading, since every decoder number in them was taken at or
near the last layer.

### Added: `--layers` on the hand-written probe, and one forward pass per seed

`scripts/handwritten_probe.py --layers all` sweeps every hidden-states entry.
The bank now holds all layers from a single forward pass and the head slices a
different row per layer, so a 29-layer sweep costs 25 extractions rather than
725. Verified with a call counter rather than by reading the code: 4 seeds, 6
layers, 24 head fits, 4 extractions. Both full sweeps together took 171s.

The layer report ranks by **worst cell**, not mean, which is how finding 4 of 008
became visible: layer 15 has the best worst-cell and the smallest frame-minus-free
gap of any layer, while layer 14 has the best mean.

### Fixed: a textual route narrated a chart that did not exist

Observed in the demo. "How does Microsoft describe its competitive risks?"
routed textual at 0.885 and retrieved 8 real passages, then printed a chart
warning ("the query returned no rows; nothing to chart") and the narration "The
chart above shows the requested figures."

A textual route now skips chart building entirely, traces the skip as ok with a
reason, and narrates through a new `narrate_passages()` with its own prompt that
reports what the filing says, attributed, and never mentions a chart. Grounding
for a prose answer means every quoted figure appears in a retrieved passage,
which is the right question for prose. `StubBackend` gained a matching branch so
it quotes the excerpt instead of falling through to the chart narration.

**A numeric route returning no rows still reports a real failure**, and that is
asserted separately, because a blanket fix would have hidden the genuine case.
9 tests. `answer.chart` is now `None` on a textual route; every consumer already
guarded for that.

### Added: `scripts/diagnose_sections.py`

For the Intel misses. Prints every `Item N` heading with surrounding text, the
candidate spans and why each was rejected, and tests the specific hypothesis
that a filer styles the body heading with no `Item` prefix so only the
contents-page row matches. Validated against a synthetic filing built that way:
it reproduced Intel's exact miss message and named the cause.

### Measured: all four router arms on the hand-written set

`artifacts/findings/007`. The encoder beats the TF-IDF control on freely phrased
questions by +0.0867, 95% CI [+0.0408, +0.1326], 17W-4L-4T, sign-test p=0.0072.
The decoder loses to it by -0.0778, p=0.0266. Both paired on seed, 25 seeds.

The per-cell table reverses the ranking and is the actual finding: TF-IDF wins
numeric (0.887) and hybrid (0.807), the decoder wins textual (0.867 against
TF-IDF's 0.273), and the encoder wins none while placing second in all three.
The encoder's aggregate win is the absence of a weak cell, not a strong one.

Also measured: the trained arms are calibrated to within 0.015 on frame-phrased
questions and overconfident by 0.10-0.19 on free ones, while TF-IDF is
underconfident everywhere. This **amends finding 2 of `findings/006`**, which
attributed the 83% clarification rate to a confidence collapse; the rate is real
but the cause is control underconfidence, and one global threshold cannot serve
arms that err in opposite directions. Amended in place in 006 rather than
retracted.

**Invalidates:** nothing. New measurement on the hand-written set; corpus
fingerprint unchanged at `4e36948173c4`.

### Ran: 16-filer ingest, and the first section extraction outside Apple

47 filings, 207 MB from EDGAR, 80 requests, zero retries, zero errors.
**Section hit rate 0.9362.** `longest_clean_span` fired on all 44 successful
extractions and the fallback was never needed, so the contents-page guard did
not change a single answer at this scale.

Every failure is **Intel**: all three filings, both sections, all reported as
"heading found but extracted span below minimum length". Bounded and
diagnosable; not yet diagnosed.

### Known, not yet fixed

- **The textual route narrates a chart that does not exist.** A pure-textual
  question returns no rows, so `build_chart_spec` warns "the query returned no
  rows; nothing to chart" and the narrator falls through to "The chart above
  shows the requested figures." Actively misleading, and it would be noticed in
  a presentation. The pipeline should not narrate from rows on a textual route.
- **Retrieval takes 11.7s on the first call and 5.0s after.** That is the bge
  model loading per process, not the vector search (the trace shows retrieval at
  99.6% of total). A 12-second pause mid-demo.
- **Intel's sections**, above.

### Operational: Postgres in userspace, no root and no docker

The node has no `psql`, no `initdb`, no docker and no conda. Postgres 17.11 with
pgvector 0.8.1 now runs from `~/pgenv`, installed via micromamba from
conda-forge in a single solve so the extension matches the server's major
version. Cluster in `~/pgdata`, bound to 127.0.0.1 on port **54329** with
scram-sha-256, socket in `/tmp/pgsock-$USER` because `/home` is NFS and Unix
sockets there are unreliable. All five migrations applied; `db-health` reports
`ok: true` with pgvector present and the embedding dimension consistent.

Port 54329 rather than 5432 so it cannot collide with another user, and
password auth rather than trust because an unauthenticated listener on a shared
research box is other people's business.

### Note: the node had been running an older corpus than the PC

`src/chartgen/router/datagen.py` was 34,063 bytes on the node against 39,758 on
the PC, so the final vocabulary expansion from the 2026-11-03 session had never
reached it. Nothing had been run there since, so no record is affected, but any
run started tonight before the rsync would have been against a different
benchmark while appearing comparable. Synced.

---

## 2026-11-03 (overnight, GPU 2)

### Vocabulary expanded — **corpus 4a9473f176ea → 4e36948173c4**

`src/chartgen/router/datagen.py`

The slot vocabulary was the hard ceiling on every experiment in the project and
nobody had noticed. `generate()` could not exceed **per_class=432** before
failing to find unique textual questions, because a template's available fills
are the product of its slot cardinalities and the thinnest textual template
(`txt_seasonality`, whose only slot was `{metric}`) had **12**.

That bound everything downstream: per_class sets the dev-set size, which sets
the binomial noise floor, which is what every paired comparison is measured
against. The numeric and textual contrastive dev cells held ~17 examples, where
a single example moves the score 6 points.

```
companies           30 ->  111      metrics             12 ->  45
narrative_metrics    6 ->   18      risk_topics         14 ->  40
narrative_subjects   6 ->   24      years                8 ->  11
```

`txt_seasonality` also gained a `{company}` slot — "what does management say"
with no company named was a worse question regardless.

**per_class ceiling: 432 → ~4000.** Verified: 9000 examples generate in 0.1s,
all unique, all 93 templates used.

**The leakage profile is unchanged**, which is the check that mattered: TF-IDF
on `template_disjoint` went 0.801 → 0.780 overall and 0.761 → 0.720 contrastive,
marginally *harder*. The top features are still frame words (`does`, `what does`,
`say`, `describe`). Quadrupling the content vocabulary didn't help a bag of words
because, per findings/003, it was never using content words — an independent
confirmation of that finding from a direction I wasn't looking.

### Added: four sweep configs and `scripts/node/run_batch.sh`

Measured cost is **495 ms per config-seed** at per_class=600, so the budget is
far larger than anything attempted so far:

```
headline_v4      24 cfg x 100 seeds   2400 runs   ~20 min   + 6 banks
depth_decoder    60 cfg x 100 seeds   6000 runs   ~50 min   banks shared
depth_encoder    28 cfg x 100 seeds   2800 runs   ~23 min   banks shared
model_scale      12 cfg x 100 seeds   1200 runs   ~10 min   + 4 new banks
                                     12400 runs  ~102 min
```

`depth_decoder` sweeps all 29 layers rather than sampling 10, which costs nothing
extra: one forward pass caches every layer and the head slices. `model_scale`
tests whether the first-mention heuristic from findings/005 is a small-model
artifact, across Qwen2.5 at 0.5B/1.5B/3B. 7B is deliberately excluded — ~15GB
against 18GB free is not enough margin.

`run_batch.sh` runs them sequentially in one tmux window, **most-decisive-first**
so the morning deadline truncates the least valuable work, validates every
config before claiming a GPU, resolves one shared deadline for the whole batch,
and continues past a failed sweep rather than losing the night's remainder.

### Fixed: the container's copies of all four node scripts were stale

`scripts/node/{run_shard,launch_night,preflight,stop_all}.sh`

Found while composing the batch runner. `run_shard.sh` on the node takes
`<gpu> <shard> <n_shards> <config>`; the container's copy had the older
three-argument form, so a runner written against it would have passed the shard
index where the config path belongs and run a sweep on a file named `0`. All
four were 20-50% smaller than the node's. Synced from the node's copies, with
tests asserting the batch runner matches the real signature and references only
configs that exist.

Worth noting this is the mirror of the delivery problem below: files can go stale
in **either** direction, and the container is not automatically the newer side.


### Added: `scripts/subordination_probe.py` and `artifacts/findings/005`

The pre-registered test of findings 004's mechanism, on templates that did not
exist when the hypothesis was formed. Four matched frames: a NUMERIC and a
TEXTUAL question with an identical word multiset, differing only in which slot
occupies the asked-for position.

Result, 25 seeds: decoder 0.6740, encoder 0.1848, paired +0.4892
[+0.3711, +0.6073], 24-1 seeds, p=0.0000. **The encoder lands BELOW three-class
chance** (0.3333), so it is not merely blind to grammatical role -- its topical
vector points actively at the wrong class. Confidently wrong is a different
failure from uninformative.

- `generate()` gained a `templates=` override so the probe runs on its own
  corpus. The main fingerprint stays `4a9473f176ea` and no record is
  invalidated for a question only the probe asks.
- The matched-pair construction is verified mechanically (identical literal-word
  multiset AND slot multiset per pair), with a test that the checker fires on a
  one-word drift. That check is the probe's only claim to validity, so it is not
  left to inspection.
- P1 runs before any model loads: the TF-IDF control came back at 0.0708, far
  below the 0.5 written as chance, because the two halves of a pair sit in
  different cells and the split holds out one per cell -- so a held-out
  template's lexical twin is usually in training with the opposite label. The
  probe is adversarial rather than uninformative.

**Two corrections to my own design, both recorded in findings 005.** The hashed
arm was added as a "no signal" reference and that was wrong: it is a bag of
hashed tokens, hence order-blind and lexically informed, so it is a fourth
MISLED baseline (0.0492, next to TF-IDF's 0.0708) and not neutral. Reading it as
neutral made the script print the wrong verdict on the first run. The verdict now
compares against analytic three-class chance, since no empirical no-signal
baseline exists in this design.

And **frame C was confounded**: `"Alongside {risk_topic}, {company} {metric}"`
reads as relating two topics, which is what the HYBRID scaffolding looks like,
so both arms failed it (decoder exactly 0.0000 on both halves) for a reason
unrelated to the hypothesis. Rewritten with a concessive that cannot conjoin the
nouns. The probe needs re-running before the position question is settled.
Frames A/B/D alone give +0.566, which is recorded but is NOT the number to use --
dropping a frame after seeing it hurt is selection on the outcome.


### Recorded: `artifacts/findings/004_decoy_subordination.md`

The v3 replication and the per-template breakdown. Headline changes:

- **The encoder's easy-question advantage replicates**: +0.1021 on corpus
  73c1802b0c6e, +0.0998 on 4a9473f176ea. Two corpora, 25 seeds each. This is the
  project's most robust result.
- **"Decoder wins contrastive" is RETRACTED as mix-dependent**: +0.1397 on v2
  became +0.0201 on v3 with 20 templates added. `acc_contrastive` is a weighted
  average over cells that behave differently, and the weights are the template
  mix, so the number was never a property of the arms. The paired test behind it
  was correct; the quantity was not meaningful.
- **The surface-form hypothesis is falsified.** explicit-rejection -0.0201 vs
  noun-swap -0.0059. It was recorded as a prediction with its own falsification
  condition before the run, which is why one reading settled it.
- **New, post-hoc, NOT confirmed**: the decoder's edge is in `decoy` templates
  (+0.1907), concentrated in two NUMERIC questions carrying risk vocabulary in a
  subordinate clause (+0.5714, +0.4792) where the encoder falls to near chance.
  Proposed mechanism is clause subordination. findings 004 records a
  pre-registered test on matched pairs that do not yet exist.
- **The decoder scores exactly 0.000 on three templates across all 25 seeds**,
  including `hyb_coincide` where the encoder gets 0.8519. That cuts against the
  subordination story rather than supporting it, and findings 004 says so.

### Fixed: `--where` can filter on corpus; corpus check precedes the label check

`scripts/compare.py`

A sweep launched with a stale config wrote 24 records into `arm_pooling_v2` on
the new corpus, leaving that experiment holding two corpora with identical
configs. The duplicate-label guard fired first and reported collisions, which is
true but unhelpful -- and worse, there was no way to read the experiment at all,
so the guard had destroyed access to the results it was protecting.

`corpus` is now a `--where` pseudo-key reading the environment fingerprint
(a run is subject to a corpus rather than choosing one, so it is not a config
field). The corpus check runs before the duplicate-label check and lists the
exact flags to recover each corpus. `--where corpus=73c1802b0c6e,per_class=200`
returns the canonical 24-row v2 table.

### Note on delivery, not code

Several files reported as delivered had not actually changed on disk: committing
the same path repeatedly from this session can return success while leaving older
content in place. It produced a config file still saying `arm_pooling_v2` after
being edited to `v3`, which cost roughly half an hour of misdirected debugging
(blamed on rsync ordering, which was innocent). Copying to a fresh path and
re-committing fixes it immediately. All 20 files delivered tonight have since
been verified byte-for-byte.

## 2026-11-02 (overnight, GPU 2)

### Fixed: diagnostics ran at dev_fraction 0.2 while experiments use 0.25

`scripts/eval_sizes.py`, `scripts/per_template_errors.py`

`ExperimentSpec.dev_fraction` is 0.25. Both diagnostics hardcoded 0.2.

For `eval_sizes` that made every subset size and binomial floor it reported
describe a split no run had used: floors overstated, observed/floor ratios
understated (2.87 and 2.95 against the true 3.34 and 4.07). `findings/002` is
corrected. The conclusion survived only because the error happened to run in the
conservative direction.

For `per_template_errors` it was fatal. A different `dev_fraction` is a
different dev set, so its replication of the training loop diverged from the
recorded runs by up to **10 accuracy points** — and its whole purpose is to
attribute errors to individual templates, which that would have made confidently
wrong. Caught only by the script's own validation against recorded per-seed
accuracy, which is now the pattern to copy for any script that re-implements
core logic.

Both now read `dev_fraction` from `ExperimentSpec`, with a test asserting they
cannot drift apart and another asserting the replication is bit-identical to
`run_router_experiment`.

### Added: `scripts/per_template_errors.py`

Per-template error rates for both arms, grouped by the contrastive strategy each
template's `note` describes (explicit-rejection / noun-swap / decoy). Tests
whether the decoder's contrastive advantage is concentrated in templates whose
trick is an instruction-like surface marker, which is the mechanism proposed for
the arm_pooling_v2 trade-off. Validates its own replication before reporting.

### Added: sign test on paired comparisons, and ties excluded from it

`src/chartgen/experiment/seeds.py`, `scripts/compare.py`

The paired report gave a t-interval on the mean difference and a raw win count,
but tested only the interval. On `acc_easy` the encoder won 19 of 25 seeds while
the interval spanned zero — the direction reliable, the magnitude small. Both
are now reported.

`PairedComparison` gained `n_losses_a` and `n_ties`. The first version of the
sign test derived losses as `n_pairs - n_wins_a`, which charges every tie to one
side. On `acc_contrastive_textual` the decoder sat at 0.9925, so most seeds tied
at 1.0: that turned 9 wins against 1 real loss (p=0.0039) into 9 against 16
(p=0.2295) and reported a real effect as chance, while the interval in the same
block said +0.1813 [+0.0764, +0.2863]. The two halves of the report
contradicted each other and my arithmetic was the reason.

### CORPUS CHANGE: +20 contrastive templates — **73c1802b0c6e → 4a9473f176ea**

`src/chartgen/router/datagen.py`

**Records on the two corpora are not comparable.** This is the first corpus
change since the fingerprint was added, so `scripts/compare.py` now refuses to
mix them rather than leaving it to be noticed. 73 → 93 templates.

Added 10 `numeric/contrastive` and 10 `textual/contrastive`. Those cells had 6
templates each against `textual/easy`'s 20, so the balanced split could only put
~9 examples of each in dev — one example moved the score 11 points, and no
paired test on either cell could resolve anything.

Dev contrastive cell sizes, balanced split, 8 seeds:

```
            per_class=200        per_class=400       before
numeric     17.1 (sd 0.83)      34.9 (sd 0.83)       ~9-10
textual     16.8 (sd 0.89)      33.6 (sd 0.74)       ~9-10
hybrid      27.6 (sd 0.52)      54.4 (sd 0.74)
```

Difficulty balance also evened out, 211/389 contrastive/easy → roughly 299/301.

**What this did NOT do: make the benchmark harder.** See
`artifacts/findings/003`. A TF-IDF control within the new corpus puts the
original 12 contrastive templates at 0.964 and the 20 new ones at 0.953 —
indistinguishable, with 20 of 27 at exactly 1.000. Numeric and textual
"contrastive" templates were never contrastive: the discriminative signal is the
syntactic frame ("what does X say", "how much did X spend"), not the subject
noun the design was manipulating. Only `hybrid/contrastive` resists keyword
matching, at 0.532.

So raising the numeric/textual counts cut hybrid's share of the contrastive
subset from 55% to 40% and **raised** the TF-IDF contrastive floor from 0.634 to
0.761 by dilution. Kept anyway, because the power problem was real and this is
the right fix for it, and the per-cell metrics mean the dilution hides nothing.
**Report `acc_contrastive_hybrid`, not `acc_contrastive`.**

### Fixed: two templates shared an id

`txt_characterize` and `txt_mitigation` were each defined twice, once
`textual/easy` and once in the block added above. Renamed the new ones to
`txt_characterize_drivers` and `txt_manages_exposure`.

Not cosmetic: `template_disjoint` groups holdout by `template_id`, so one id
covering two templates makes them a single holdout unit. Both collisions spanned
difficulty cells, so holding out the easy template dragged the contrastive one
into dev with it — corrupting the exact `(label, difficulty)` cell balance that
`template_disjoint_balanced_split` had just been written to guarantee.

The only signal was `summarize()` reporting `templates_used` (91) below
`templates_available` (93), and nothing compared those two numbers. Added
`_assert_unique_template_ids()`, which runs at import, plus a test that the
guard actually fires and one that every template id reaches the generated
corpus.

### Fixed: the `pooling` axis did nothing on the encoder arm — **VOIDS experiment `arm_pooling`**

`src/chartgen/cli.py`

`_build_extractor` hardcoded `pooling="cls"` in the encoder branch, ignoring
`args.pooling`. So `--pooling` and the `pooling` sweep axis had no effect on
that arm.

Consequences, in order of how bad they are:

1. **Experiment `arm_pooling` is void.** Eight of its sixteen configs are
   duplicates: encoder x {last, mean} was one computation under two
   `config_id`s, writing metrics identical to sixteen decimal places. Replaced
   by `arm_pooling_v2`. Do not read the `arm_pooling` rows.
2. **A criticism of `arm_comparison` was wrong** (findings 002, R4). That sweep
   was said to handicap the encoder with last-token pooling. It never did — the
   encoder ran at CLS throughout, which is what bge is trained for. The sweep
   still needed redoing, but because the *decoder* was the handicapped arm, not
   both.
3. `cls` was absent from the `arm_pooling` grid as an explicit value despite
   being what the encoder had been silently using. It is in `arm_pooling_v2` for
   both arms.

The hardcode had a real motive: `--pooling` defaulted to `"last"`, and an
encoder honouring that default would silently degrade bge. Fixed properly with
`ARM_DEFAULT_POOLING` and `--pooling` defaulting to `None`, so an explicit value
is always honoured and an omitted one resolves per arm (decoder `last`, encoder
`cls`).

**Generic guard added.** `bank_for` now tracks extractor identity against the
`EXTRACTOR_AXES` key that produced it. Two different keys resolving to one
extractor identity means a swept axis has no effect on the features, and the
sweep prints a loud `!! IGNORED AXIS` block naming which axis collided. This
bug was found by noticing two rows agreed to sixteen decimal places; the guard
makes that detection automatic rather than lucky.

The feature cache is **not** affected — it keys off `extractor.name`, which
reflects the extractor's real config, so the only encoder entry ever written was
correctly labelled `cls`. Nothing cached is mislabelled and nothing needs
clearing.

### Added: corpus fingerprint — **does NOT change results; protects all future ones**

`src/chartgen/router/datagen.py`, `src/chartgen/experiment/registry.py`,
`scripts/compare.py`, `scripts/reindex.py`

Nothing in a run record said which question corpus produced the number.
`index.csv` carried arm, layer, split, n_train and seed — the entire model
configuration and nothing at all about the data. Adding a single template
changes every generated question, so it changes every accuracy, while the rows
go on sitting in the same table looking like a sequence of results.

`corpus_fingerprint()` returns a content hash over the template set (ids,
labels, patterns, difficulties) and the slot vocabulary, hashed separately as
well as jointly so a mismatch report can say which one moved. Current corpus:
**`73c1802b0c6e`, 73 templates.**

- Order-independent: reshuffling the template tuples in the source does not read
  as a different corpus. A guard that cries wolf gets turned off.
- Automatic: `RunRecord.__post_init__` fills `environment` from
  `environment_snapshot()` when empty, so every new record is fingerprinted
  without any call site remembering to do it.
- Enforced: `scripts/compare.py` **refuses** (exit 1) to print a table or run a
  paired test across records with different `corpus` values, naming which
  configs sit on which corpus.
- Honest about the past: records written before this change have no corpus
  field. They report as `unknown` and compare.py prints a note rather than
  assuming they match, because assuming is the failure this prevents. All
  pre-existing records were produced on `73c1802b0c6e`.

Also added `pooling` to `INDEX_COLUMNS`. It was an axis of `pooling_sweep`
varied across three values, and it never reached the index — three rows
differing only by pooling were indistinguishable there. Re-run
`scripts/reindex.py` to backfill it for existing records.

### Fixed: `reindex.py` took a bare positional while `compare.py` takes `--runs`

`scripts/reindex.py --runs artifacts/runs` read `"--runs"` as the directory and
failed with `no such directory: --runs`, a confusing error for a correct-looking
command given the sibling script wants that flag. Now argparse with `--runs`;
the positional form still works, and giving both conflicting forms errors.

### Added: `template_disjoint_balanced` split — **does NOT invalidate old records**

`src/chartgen/router/splits.py`

Template-disjoint splitting stratified by `(label, difficulty)` rather than by
`label` alone. The old strategy left the difficulty mix in dev to chance: the
contrastive dev subset measured 60, 17, 59, 33 and 59 examples across five
seeds, so seed 1 was reading contrastive accuracy off 17 examples. Observed
per-seed sd was ~2.95x the binomial floor for the subset size, and that
composition noise is what made every contrastive paired test span zero.

The balanced variant holds the contrastive subset at 42-43 on every seed:
subset-size sd **16.27 -> 0.53**.

Added as a *new strategy* rather than a fix to the existing one, deliberately.
Changing `template_disjoint` in place would silently invalidate every record in
`artifacts/runs/` while leaving them looking valid. `template_disjoint` is
verified byte-identical across 25 seeds against a verbatim reimplementation of
the pre-refactor algorithm (`test_template_disjoint_draw_order_is_unchanged_by_the_refactor`).

Records on the two splits are **not comparable as accuracy numbers** — they are
different dev sets. Compare arms within a split; compare the splits only on
their interval widths.

Refactored the shared holdout logic into `_template_holdout_split(cell_of=...)`.
Rng consumption order is fixed (cells sorted, each `sorted()` then shuffled,
then train, then dev), which is what preserves reproducibility.

- `src/chartgen/router/splits.py`: `_template_holdout_split`,
  `template_disjoint_balanced_split`, `make_split` dispatch, module docstring
- `src/chartgen/cli.py`: `--split` accepts the new strategy
- `tests/test_regressions.py`: +5 tests (section 15)

### Added: `scripts/eval_sizes.py` — diagnostic, no effect on results

Reports dev subset sizes per seed, the measurement granularity they imply, the
binomial noise floor at the observed accuracy, and the ratio of observed to
floor. That ratio is the question "would more seeds help?" answered numerically:
above ~1.5 the variance is composition and seeds help; near 1.0 the subset is
the bottleneck and only more examples help.

This is what found the split defect above. It also prints the seeds needed for a
given interval width, which is how the 25-seed figure in `arm_pooling` was
chosen rather than guessed.

### Added: `configs/sweeps/arm_pooling.yaml` — supersedes `arm_comparison`

16 configs x 25 seeds = 400 runs. Axes: `arm` x `split` x `pooling` x `layer`.

`arm_comparison` fixed `pooling: last` for both arms, which made its table
unusable as a headline result for two reasons. It handicaps the encoder
(bge-base is trained for CLS or mean pooling) and it handicaps the decoder
(whose best measured config, layer 28 + mean at 0.9461, sits *above* the
encoder's best number in that table, 0.9261). Comparing two architectures each
at its weaker configuration is not a comparison, just two unequal handicaps.

25 seeds because every 5-seed paired test spanned zero, and the measured paired
sd of 0.0607 implies ~0.025 half-width at n=25 versus 0.075 at n=5.

`split` is an axis so the variance reduction from the balanced split is measured
rather than assumed. The split is not part of the bank cache key, so this costs
nothing. Only `encoder x mean` is a new forward pass; the other three banks are
already cached.

### Fixed: `scripts/compare.py --paired` accepted only one axis

`--paired pooling=mean pooling=last` matched on a single key and silently
selected whichever row sorted highest, so on a two-axis sweep it would compare
different layers while appearing to hold layer fixed — and then print a verdict.

Now accepts comma-separated multi-axis selectors
(`layer=28,pooling=mean`) and **refuses** an ambiguous selector, listing the
candidates, rather than picking one. Reporting a verdict on the wrong pair is
worse than refusing to report.

### Recorded: `artifacts/findings/002_benchmark_saturation.md`

The session's findings, including three retracted claims (R1-R3) and two
falsified hypotheses. Read this before writing anything up — several plausible
results from this session do not survive their paired tests.

---

## Earlier (initial build)

See `artifacts/findings/001_dataset_leakage.md` and the 83 regression tests in
`tests/test_regressions.py`, each of which corresponds to a specific silent
defect found during the build. Notable items:

- `src/chartgen/compat.py`: transformers 5.x removed `torch_dtype` in favour of
  `dtype`. Version-checked rather than try/except because the failure modes are
  asymmetric — `torch_dtype` on 5.x raises loudly, while `dtype` on 4.x is
  absorbed by `**kwargs` and silently loads float32 instead of bfloat16.
- `scripts/node/run_shard.sh`: had conflated GPU index with shard index, so
  running alone on GPU 2 was read as "shard 2 of 4" and silently covered a
  quarter of the grid.
- `src/chartgen/router/features.py`: `select_layers` raises on an out-of-range
  absolute layer index rather than wrapping it. Absolute indices are not
  comparable across models of different depth (Qwen2.5-1.5B has 28 layers,
  bge-base has 12), and wrapping turned "layer 28" into bge layer 2 while
  labelling both 28.
- `src/chartgen/cli.py`: `bank_for` keyed on all extractor axes
  (`arm`, `pooling`, `model`, `batch_size`), not just `arm` — otherwise the
  pooling sweep would have reported three identical results.
- `src/chartgen/experiment/registry.py`: `index_row` reads both flat and nested
  metric shapes, so `acc_contrastive` appears in `index.csv` for sweeps and
  single runs alike.

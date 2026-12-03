# Start here — state as of 2026-11-09 21:10 PST

Written during the 2026-11-09 evening session. Read this, then `CHANGELOG.md`,
then `artifacts/findings/` in order.

**The headline: the system runs end to end on real SEC filings.** That was the
project's load-bearing unknown and it is now answered. Eleven of twelve staged
checks pass against Apple's real 10-K, through Postgres, with the SQL specialist
answering off real XBRL and retrieval returning real Risk Factors passages.

---

## Do this first

On your PC:

```bash
for D in src scripts tests configs; do rsync -av --exclude '__pycache__' /mnt/c/chartgen/$D/ hchristophersen@seas-gpu-node-01:~/chartgen/$D/; done
rsync -av /mnt/c/chartgen/NEXT_SESSION.md /mnt/c/chartgen/CHANGELOG.md hchristophersen@seas-gpu-node-01:~/chartgen/
```

On the node:

```bash
cd ~/chartgen && source .venv/bin/activate
pg_ctl -D $HOME/pgdata status || pg_ctl -D $HOME/pgdata -l $HOME/pgdata/server.log start
python -m chartgen.cli db-health      # expect ok: true
python -m pytest -q                   # expect 127 passed
python scripts/smoke_e2e.py --up-to sections   # 5 stages, no GPU, ~2s
```

`configs` in that rsync loop matters. Leaving it out is what failed
`test_batch_runner_only_names_configs_that_exist`.

---

## The database

Postgres 17.11 with pgvector 0.8.1, in your home directory, no root and no
Docker. Installed through micromamba from conda-forge in one solve so the
extension matches the server's major version.

| | |
|---|---|
| binaries | `~/pgenv/bin` (added to `.venv/bin/activate`, so `source` it) |
| data | `~/pgdata` |
| socket | `/tmp/pgsock-$USER` (local disk; `/home` is NFS and Unix sockets there are unreliable) |
| address | 127.0.0.1 port **54329**, scram-sha-256 |
| start | `pg_ctl -D $HOME/pgdata -l $HOME/pgdata/server.log start` |
| stop | `pg_ctl -D $HOME/pgdata stop` |

Port 54329 rather than 5432 so it cannot collide with another user on the node,
and password auth rather than trust because an unauthenticated listener on a
shared box is other people's business.

It is a daemon. Stop it when you are done with a stretch of work.

---

## Where the science is

**Read `artifacts/findings/008` first, then `006`. 007 is corrected by 008 and
should be read only for its calibration findings.**

**The decoder's final layer is one of its worst: 24th of its 29.** Read at
layer 28 it loses to a bag of words by -0.0778; read at layer 14 it beats it by
+0.1578, and at layer 15 its freely-phrased numeric accuracy is 0.820 rather
than 0.373. **The encoder's final layer genuinely is its best** (12 of 13). That
asymmetry has a clean mechanism: bge is trained to emit a sentence
representation at its output, while Qwen's output layer is trained to predict
the next token, so representation quality peaks mid-stack. Reading a decoder at
-1 because that is where an encoder's signal lives is a category error, and
every decoder number in findings 002 through 007 inherits it.

**So "one decoder, two roles" survives**, conditional on reading mid-stack. 007
said it was narrowed; that was the artifact talking.

**THE CAVEAT, and it governs how to use the above.** The best layer was chosen
after seeing the result, so +0.1578 is a maximum over 29 correlated tests and is
optimistic. The *shape* is what carries the finding: layers 13-16 form a
contiguous block all clearing the control, and the curve is smooth. The negative
claim ("layer 28 is a poor readout") needs no correction at all. **Do not quote
+0.1578 in the write-up until the layer has been pre-committed from the
generated corpus**, which is open item 1.

**No single layer is best at all three route classes**, in either arm. Numeric
peaks early-to-mid, textual late (decoder) or mid (encoder), hybrid early. Any
single-layer readout is a compromise.

**Calibration was measured, not assumed, and this part of 007 still stands.**
Trained arms are within 0.015 on frame-phrased questions and overconfident by
0.10-0.19 on free ones. TF-IDF is underconfident everywhere, by 0.24 on frame
phrasing. This amends finding 2 of 006 in place.

36 hand-written questions, 3 route classes by 2 phrasings, 6 per cell. Half
built on the generator's own frames, half phrased naturally with openings shared
across all three labels so the opening cannot leak the answer.

Then from 006, still standing:

1. **The frame effect is real on hand-written questions.** TF-IDF scores 0.9222
   frame-phrased against 0.6556 free-phrased. Gap +0.2667, 95% CI
   [+0.2189, +0.3144], 25/25 seeds. So `findings/003` was not an artifact of the
   generator.
2. **83% of naturally phrased questions get a clarifying question instead of an
   answer** with TF-IDF routing. Real, but see 007: the cause is control
   underconfidence, not a general confidence collapse. The encoder brings this
   to 12%.
3. **The textual collapse is specific to bag-of-words features.** TF-IDF gets
   0.273 on textual/free against 0.993 on textual/frame, because natural textual
   phrasing lacks the request verbs (`say`, `describe`, `cite`) the templates
   lean on. Both trained arms repair it: encoder 0.793, decoder 0.867. So it is
   not a property of freely-phrased textual questions.
4. **For hybrid it is calibration, not classification.** All 12 hybrid questions
   route correctly; only 5 clear the threshold. Two different failures, and a
   threshold change fixes only one.
5. **"Routed right and answered" rewards overconfidence.** The hashed control is
   worse at the task (0.4956 vs 0.6556 free) and scores better on that metric
   (0.3400 vs 0.1556), because extreme logits clear the threshold. Never report
   it without accuracy and confidence beside it.

Earlier results, unchanged, on the generated corpus: the encoder's +0.10
easy-question advantage (two corpora, p=0.0000 both times); the arms
indistinguishable on hard hybrid; the decoder encoding word order where the
encoder encodes none, spent on a first-mention heuristic.

**Six claims were retracted** in findings 004 and 005. Do not re-derive them:
"contrastive peaks at layer 21", "mean pooling wins at every depth", "the
decoder wins contrastive questions", "the encoder scores below chance".

---

## Open, in the order I would do them

1. **Pre-commit a layer from the generated corpus, then evaluate once on the
   hand-written set.** `depth_decoder` in the 2026-11-09 batch swept all 29
   layers on the generated corpus at 100 seeds. Pick the layer from that curve,
   then run the hand-written probe at that one layer. The layer choice is then
   made on different data from the evaluation, which removes the selection
   effect described in the caveat above and produces the number that belongs in
   the write-up. **This is the highest-value open item and everything in
   `findings/008` is exploratory until it is done.**
   ```bash
   python scripts/compare.py depth_decoder          # read the curve
   python scripts/handwritten_probe.py --arms tfidf,decoder --layer <L> --seeds 25 --gpu 3
   ```

1b. **Then compare the two arms paired against each other** at their
   pre-committed layers, not just each against TF-IDF. The decoder-vs-encoder
   ordering (0.8133 against 0.7422) is currently inferred from two separate
   comparisons.

1c. **Try a concatenated multi-layer readout.** `select_layers` already accepts
   a list and concatenates, so a head over layers 4, 7 and 15 is nearly free. If
   it beats every single layer, the "best depth depends on the route" problem
   dissolves without needing to know the route first.

2. **Recalibrate the threshold per arm.** `findings/007` finding 3 shows one
   global threshold cannot work: TF-IDF is underconfident by 0.15 on free
   phrasing and the decoder overconfident by 0.19.
   `eval/calibration.threshold_analysis` produces the accuracy-versus-ask-rate
   table and has only ever been fed generated questions.

3. **Expand to 150 hand-written questions, 25 per cell.** Six per cell detects
   the effect and is too few to localise it; the per-cell numbers in finding 3
   should be read as pointing at where to look. Keep the shared-opening
   constraint, and keep the design assertion that refuses to run when it breaks.

4. **Add textual templates whose frames carry no request verb**, since that is
   the specific gap. Changes the corpus, so new fingerprint; invalidates nothing
   recorded under the old one.

5. **Measure the prompted arm.** `PromptedArm` exists in `arms.py` and has never
   been run. For a project about compound systems, whether the router needs
   training at all is the baseline that decides whether the trained router earns
   its place. **Use Qwen2.5-1.5B-Instruct (~3GB), not the configured 7B**: `/home`
   had 16G free and the 7B is ~15GB. The 1.5B is also the better experiment,
   because running the prompted arm on the *same weights* that supply the
   frozen features tests "one decoder, two roles" directly, where a larger
   prompted model would confound capability with method.

6. **Fix Intel's section extraction.** Diagnosed 2026-11-09, not fixed.
   Intel's 10-K uses a **cross-reference index** rather than Item headings: all
   23 `Item N` matches sit in a table at the back of a 575k-character document
   mapping items to page ranges, while the body uses a bare "Risk Factors"
   running header, 17 occurrences with no Item prefix. The real section starts
   at offset 230,877. So the only Item-anchored span is a 25-character index
   row.
   The fix is a title-anchored start pattern, gated to fire only when
   Item-anchored extraction yields nothing usable, reusing the existing
   clean-span selection so the running-header repeats do not truncate it. **The
   hard part is the end marker**, because Intel's body has no "Item 1B" to stop
   at; the candidates are the next topic heading or a character budget derived
   from the index's own page range. Changes the extraction path for all 47
   filings, so it wants a session with room to re-ingest and re-measure the
   0.9362 hit rate, not a late evening.
   ```bash
   python scripts/diagnose_sections.py --ticker INTC --years 1
   ```

7. **Explain `hyb_coincide`**, where the decoder scores exactly 0.000 across 25
   seeds and the encoder gets 0.8519. The first-mention account does not cover
   it, and an account that explains only the convenient half is not an account.

8. **The sweep batch**, whenever a GPU and an evening coincide. It is polish on a
   result that is already solid, which is why it keeps losing to everything
   above.
   ```bash
   CHARTGEN_IGNORE_OTHER_USERS=1 GPUS=2 bash scripts/node/run_batch.sh
   ```

---

## The demo

**Verified working end to end on 2026-11-09.** Four questions, not three. The
fourth is one the system refuses.

Database currently holds 16 filers, 3 annual reports each. Apple returns five
fiscal years (2022-2026); Nvidia's hybrid question fires both specialists and
returns 5 rows plus 8 passages, 26.9B to 215.9B at +702%.

```bash
export CUDA_VISIBLE_DEVICES=3
python -m chartgen.cli ask "What was Apple revenue by fiscal year?" --offline --embedder bge
python -m chartgen.cli ask "How does Microsoft describe its competitive risks?" --offline --embedder bge
python -m chartgen.cli ask "Can you tell me if Nvidia's results line up with the risks it flagged?" --offline --embedder bge
python -m chartgen.cli ask "For Apple, put the revenue figures next to what they say drove them." --offline --embedder bge
```

`--offline` stubs the language model so no 7B download is needed. `--embedder
bge` keeps the real embedder, because the chunks are bge-embedded and the hash
stand-in would search a different vector space. **Those are separate flags as of
this session**; before, `--offline` forced both and this demo would have
silently returned the wrong passages.

The fourth question abstains at 0.376 confidence. That is the better slide: it
shows calibrated abstention working and sets up finding 2.

Presentations are the last two weeks of term, 20 minutes plus 10 of questions.
Real runway before Thanksgiving is short, so draft the talk the week before.

---

## The weakest link, stated plainly

**The router is trained on synthetic questions whose labels leak through
phrasing.** That is the single biggest weakness in the project and
`findings/006` measured it: a bag of words scores 0.92 on template-phrased
questions and 0.66 on freely-phrased ones. Everything else -- the arms, the
layers, the calibration -- is being measured against a training set that teaches
frames rather than question semantics.

The fix is **more and better hand-written questions**, not a bigger model and
not more filings. 36 exist; 150 at 25 per cell is the target, keeping the
shared-opening constraint. More 10-K filings would improve retrieval and SQL
coverage and would not touch the router at all, because the router's input is
the user's question, not the filing.

Fine-tuning the decoder rather than a linear head on frozen states is a
different project, and arguably not this one: "one decoder, two roles" means one
*frozen* model serving both routing and generation. A decoder fine-tuned for
classification is no longer the model doing the generating.

## Three lessons that cost the most this session

**A diagnostic choice inherited from a different architecture is still a
choice.** The decoder was read at layer -1 from the beginning, because that is
where an encoder's signal lives, and nothing in the code or the tests had any
reason to question it. It produced a coherent, significant, publishable, wrong
result that survived three findings documents. The thing that caught it was
sweeping a parameter nobody had a hypothesis about.



**A broad `except` that substitutes a degraded path converts a hard failure into
a silent one.** `html_to_text` handed lxml a `str` carrying an XML encoding
declaration, which every iXBRL filing has. lxml raised, the handler swallowed
it, and the regex fallback ran on **every real filing, always**. No entities
decoded, no block-boundary handling. It was invisible because the fallback
produced a plausible 88,505-character section that cleared every check. The
fallback was right to exist; not recording that it fired was the bug.
`extract_sections` now reports `parser` and `section_report` aggregates it.

**A lint that cries wolf is worse than no lint.** The groundedness check rounded
one way and compared the other, flagging about half of all correct narrations as
containing invented figures. If it had shipped, the habit it would have taught
is ignoring it.

Both were found by running `scripts/smoke_e2e.py` against real data for the
first time. Neither was found by 116 passing tests, because both produced
plausible output rather than an error.

---

## Delivery, still true

Writing a file to the PC twice from the same source path can return success and
leave the older content. Copy to a fresh path, commit, then verify sizes with a
directory listing. Every file this session was verified byte-for-byte.

And staleness runs both ways. The node's `datagen.py` was 34,063 bytes against
the PC's 39,758, so the node had been on an **older corpus** for a week. Nothing
had been run there, so no record is affected, but a run started before the rsync
would have been a different benchmark while looking comparable. Check sizes
before trusting either side.

#!/usr/bin/env bash
# The Thanksgiving-break run. Six stages, most decisive first, resumable.
#
#   GPU=0 bash scripts/break_run.sh                 # the whole thing
#   GPU=0 DRY_RUN=1 bash scripts/break_run.sh        # plan only, no GPU, seconds
#   GPU=0 STAGES="1 2" bash scripts/break_run.sh     # just those stages
#   GPU=0 UNTIL="2026-11-28T14:00:00-08:00" bash scripts/break_run.sh
#
# ONE GPU, SEQUENTIALLY, ON PURPOSE. The whole list is roughly 12 to 20 hours
# and the window is about three and a half days, so there is no need to shard
# it. Sequential on one card is far easier to debug from a log four days later,
# and it leaves three cards for whoever else is on the node. The nights of
# 2026-11-17 cost more time to confusing parallelism than parallelism saved.
#
# RESUMABLE. Every stage writes a known output and is skipped when that output
# already exists. A stage that dies, or a run that hits the deadline, is
# restarted by running this script again: it picks up at the first stage whose
# output is missing. Pass FORCE=1 to redo a stage anyway.
#
# FAIL CLOSED. Before anything claims a GPU, the script checks that the code on
# disk actually has the features these stages need. On 2026-11-17 a stale
# handwritten_probe.py ran twice and reported a plausible argument error both
# times, because nothing verified the file before launching it. Feature checks
# rather than pinned hashes, so reformatting does not break the run while a
# missing function still does.
set -uo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$PWD"

GPU="${GPU:?set GPU, e.g. GPU=0}"
DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"
# Delete a model checkpoint once no later stage needs it. Off by default,
# because a re-download is cheap but surprising. Worth turning on when disk is
# the binding constraint, which on 2026-11-26 it was: 6 GB free.
CLEAN_MODELS="${CLEAN_MODELS:-0}"
# 100, not 25. The run is about 1.7 hours at 25 seeds against a window of
# days, and the spare budget buys something specific rather than decoration:
# the frozen decoder's out-of-sample result on 2026-11-18 was +0.0203 with a
# 95% interval of [-0.0002, +0.0407], missing zero by 0.0002. At 100 seeds that
# interval is about half as wide, which settles a question 25 seeds left
# genuinely ambiguous.
SEEDS="${SEEDS:-100}"
STAGES="${STAGES:-1 2 3 4 5 6 7 8 9}"
WHO="${USER:-${LOGNAME:-$(id -un 2>/dev/null || echo unknown)}}"

# Default: Friday 06:00 Pacific, which is when Harrison starts on the deck.
# NOT the usual 8am-next-morning policy, which would kill this overnight.
# RELATIVE, not a fixed date. The default was 2026-11-27T06:00, and by the
# evening of 2026-11-27 that was in the past, so the script refused to start
# with no argument at all. A hardcoded deadline is a time bomb in anything
# meant to be rerunnable, and "resume by running the same command" was the
# whole design. 16 hours is an overnight window with slack; the full run
# measures about 5 to 6 hours. Override with an absolute time when the window
# is known.
UNTIL="${UNTIL:-$(date -d '+16 hours' --iso-8601=seconds)}"
UNTIL_EPOCH="$(date -d "$UNTIL" +%s 2>/dev/null)" || {
  echo "cannot parse UNTIL='$UNTIL'" >&2; exit 1; }
NOW_EPOCH="$(date +%s)"
if [ "$UNTIL_EPOCH" -le "$NOW_EPOCH" ]; then
  echo "UNTIL='$UNTIL' is in the past" >&2; exit 1
fi

ART="artifacts"
NATURAL="$ART/natural/break.jsonl"
NATURAL7B="$ART/natural/break-7b.jsonl"
LEAKY="$ART/natural/break-leaky.jsonl"
DEVGRID="$ART/handwritten/break-devgrid"
OUT="$ART/handwritten/break"
LOGS="$ART/logs/break"
mkdir -p "$ART/natural" "$DEVGRID" "$OUT" "$LOGS"

PROBE="scripts/handwritten_probe.py"
MAKENAT="scripts/make_natural.py"
PICK="scripts/pick_config.py"
BESTLAYER="scripts/best_layer.py"
HFCACHE="scripts/hf_cache.py"

# --------------------------------------------------------------------------
# guards, all of them before any GPU work
# --------------------------------------------------------------------------
fail() { echo; echo "STOP: $*" >&2; echo "nothing was launched." >&2; exit 1; }

need_file() { [ -f "$1" ] || fail "missing $1"; }
need_feature() {
  # $1 file, $2 marker, $3 what it means
  grep -q -- "$2" "$1" 2>/dev/null || fail \
    "$1 does not contain '$2', so it is stale or wrong. Expected: $3.
   Re-sync from the PC and verify with:  grep -c '$2' $1"
}

echo "=============================================================="
echo "CHARTGEN BREAK RUN"
echo "=============================================================="
echo "  repo      $REPO"
echo "  gpu       $GPU"
echo "  seeds     $SEEDS"
echo "  clean     $([ "$CLEAN_MODELS" = 1 ] && echo 'on, frees checkpoints when done' || echo off)"
echo "  stages    $STAGES"
echo "  until     $UNTIL  ($(( (UNTIL_EPOCH - NOW_EPOCH) / 3600 )) hours from now)"
echo "  natural   $NATURAL"
echo "  reports   $OUT"
echo "  logs      $LOGS"
echo

echo "--- verifying the code on disk ---"
need_file "$PROBE"; need_file "$MAKENAT"; need_file "$PICK"
need_file "$BESTLAYER"
need_file "$HFCACHE"
need_feature "$PROBE" "parse_pooling" "per-arm --pooling (arm=value pairs)"
need_feature "$PROBE" "handwritten-split" "the dev/test split of the hand-written set"
need_feature "$PROBE" "train-on" "the three training conditions"
need_feature "$PROBE" "build_examples" "condition-aware training set construction"
need_feature "$MAKENAT" "min-gap-closed" "the corpus audit gate"
need_feature "$MAKENAT" "require-labels" "the cross-label de-leaking flag"
need_feature "$MAKENAT" "min-final" "the corpus yield floor"
need_feature "$PROBE" "parse_layer_map" "per-arm --layer"
# Stage 6 passes --model, and the probe did not have that flag until
# 2026-11-27. Without this check the stage fails three times in a row on
# "unrecognized arguments" AFTER the run has started, which happened twice: on
# 2026-11-26 because I invented the flag while writing this driver, and again
# on 2026-11-27 because a sync landed one minute too late. The whole point of
# these checks is to refuse before claiming a GPU, and this one was missing.
need_feature "$PROBE" 'ap.add_argument("--model"' "the --model override that stage 6 needs"
need_feature "$PROBE" "paired_from_reports" "paired recomputation from saved reports"
need_feature "$PICK" "TIE_BAND" "the fixed selection rule"
need_feature "$BESTLAYER" "worst_free_cell" "the fixed layer rule"
need_feature "$HFCACHE" "DELETABLE_PREFIXES" "the cache allowlist"
need_feature "src/chartgen/__init__.py" "_detach_from_foreign_mps" \
  "the structural MPS bypass"
need_feature "src/chartgen/router/paraphrase.py" "opening_label_nmi" \
  "the opening/label leak measure"
echo "  code OK"

echo "--- verifying the question design ---"
if ! python -c "
import sys
sys.path.insert(0, 'src')
from chartgen.router.handwritten import design_summary, split_summary
d, s = design_summary(), split_summary()
bad = []
if d['n'] != 150: bad.append(f\"n={d['n']}\")
if not d['balanced']: bad.append('cells unbalanced')
if not d['openings_label_balanced']: bad.append('openings unbalanced')
if d['duplicate_questions']: bad.append('duplicate questions')
if s['straddling_openings']: bad.append('openings straddle dev/test')
if s['worst_label_skew'] > 1: bad.append(f\"label skew {s['worst_label_skew']}\")
if bad:
    print('DESIGN PROBLEMS: ' + ', '.join(bad)); sys.exit(1)
print(f\"  design OK: {d['n']} questions, dev {s['by_half']['dev']} / \"
      f\"test {s['by_half']['test']}, {d['n_shared_openings']} openings\")
"; then fail "the hand-written question design is broken"; fi

if [ "$DRY_RUN" != "1" ]; then
  echo "--- verifying CUDA (60s cap) ---"
  # chartgen/__init__ steps around another user's MPS server; import it first.
  if ! timeout 60 python -u -c "
import sys; sys.path.insert(0,'src')
import chartgen, torch
if not torch.cuda.is_available(): sys.exit('cuda not available')
print(f'  cuda OK: {torch.cuda.device_count()} device(s), '
      f'mps bypass {chartgen.MPS_PIPE_DIRECTORY}')
" 2>&1; then
    fail "no usable CUDA device. On this node that is usually another user's
   MPS server; chartgen/__init__.py should handle it. Check with:
       python -c \"import sys;sys.path.insert(0,'src');import chartgen,torch;print(torch.cuda.is_available())\""
  fi

  echo "--- being a good neighbour ---"
  OTHERS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
            | while read -r pid; do
                [ -n "$pid" ] || continue
                u=$(ps -o user= -p "${pid%,}" 2>/dev/null | tr -d ' ')
                [ -n "$u" ] && [ "$u" != "$WHO" ] && echo "$u"
              done | sort -u | tr '\n' ' ')"
  if [ -n "$OTHERS" ]; then
    echo "  other users on the GPUs: $OTHERS"
    echo "  this run uses GPU $GPU only, and leaves the rest alone."
  else
    echo "  no other users' processes visible"
  fi
fi
echo

# --------------------------------------------------------------------------
# stage machinery
# --------------------------------------------------------------------------
STAGE_RUN=0; STAGE_SKIP=0; STAGE_FAIL=0

time_left() { echo $(( (UNTIL_EPOCH - $(date +%s)) / 60 )); }

deadline_hit() {
  [ "$(date +%s)" -ge "$UNTIL_EPOCH" ]
}

# $1 stage number, $2 name, $3 output path that marks it done, rest: command
stage() {
  local num="$1" name="$2" done_marker="$3"; shift 3
  case " $STAGES " in *" $num "*) ;; *) return 0 ;; esac

  echo "=============================================================="
  echo "STAGE $num  $name"
  echo "=============================================================="
  if deadline_hit; then
    echo "  deadline passed; skipping this and every later stage"
    STAGE_SKIP=$(( STAGE_SKIP + 1 )); return 0
  fi
  if [ "$FORCE" != "1" ] && [ -e "$done_marker" ] \
     && [ -n "$(ls -A "$done_marker" 2>/dev/null || echo x)" ]; then
    echo "  already done: $done_marker exists (FORCE=1 to redo)"
    STAGE_SKIP=$(( STAGE_SKIP + 1 )); return 0
  fi
  echo "  $(time_left) min to the deadline"
  echo "  \$ $*"
  if [ "$DRY_RUN" = "1" ]; then
    echo "  DRY RUN: not executed"
    STAGE_RUN=$(( STAGE_RUN + 1 )); return 0
  fi
  # One log per INVOCATION, not per stage number. Stage 5 runs three
  # conditions and stage 6 runs six model/split combinations, all sharing a
  # stage number, so a single stageN.log meant each overwrote the last. On
  # 2026-11-26 that destroyed the paired comparison for the best result in the
  # project: lora-template wrote it, then lora-natural failed and replaced the
  # file with its traceback. The slug comes from the output path, which is
  # already unique per invocation by construction.
  local slug
  slug="$(basename "$done_marker" | sed 's/\.json$//; s/[^A-Za-z0-9._-]/_/g')"
  local log="$LOGS/stage${num}-${slug}.log"
  local t0; t0=$(date +%s)
  if "$@" > "$log" 2>&1; then
    echo "  ok in $(( ($(date +%s) - t0) / 60 )) min  ->  $log"
    STAGE_RUN=$(( STAGE_RUN + 1 ))
  else
    local code=$?
    echo "  FAILED (exit $code) after $(( ($(date +%s) - t0) / 60 )) min"
    echo "  last 15 lines of $log:"
    tail -15 "$log" | sed 's/^/      /'
    STAGE_FAIL=$(( STAGE_FAIL + 1 ))
    # Deliberately not fatal. A stage that fails for its own reasons should not
    # cost the remaining days of GPU time; the later stages that do not depend
    # on it still have something to say.
  fi
  echo
}

# Shorthand for the probe with the run-wide flags already set. The legend is
# printed so a log read four days later says what "P" stood for, rather than
# showing a bare function name for every stage.
P() { python -u "$PROBE" --gpu "$GPU" --seeds "$SEEDS" "$@"; }

# Free a checkpoint, but only through hf_cache.py, which refuses anything that
# is not a Qwen or bge repository and refuses the affective-computing project's
# cache outright. Those two caches differ by one leading dot
# (~/.cache/huggingface against ~/cache/huggingface), and an rm with a slipped
# dot would delete the weights an accepted paper's runs depend on.
drop_model() {
  [ "$CLEAN_MODELS" = "1" ] || return 0
  [ "$DRY_RUN" = "1" ] && { echo "  DRY RUN: would free $1"; return 0; }
  echo "  freeing $1 (re-downloads if something needs it again)"
  python "$HFCACHE" --delete "$1" --yes 2>&1 | tail -3 | sed 's/^/      /'
}
echo "legend:  P  =  python -u $PROBE --gpu $GPU --seeds $SEEDS"
echo

# --------------------------------------------------------------------------
# STAGE 1: the natural-phrasing corpus
# --------------------------------------------------------------------------
# First because everything interesting depends on it. The audit inside
# make_natural.py refuses to write a corpus whose openings still predict the
# label, so a failure here stops stages 2 and 4 from training on something
# useless rather than producing confident numbers from it.
# 6000 sources at 8 rewrites each, not 3000 at 6. Requiring an opening to
# appear under all three labels is strict, and on a torch-free dry run it cut
# the yield to 72 questions from 150 sources. The floor is 600, matching the
# template condition's training size, so the corpus needs real headroom. More
# raw material is the right way to pay for the strictness; lowering the
# requirement would trade the leak back for yield.
stage 1 "natural-phrasing corpus (Qwen2.5-1.5B-Instruct)" "$NATURAL" \
  python -u "$MAKENAT" \
    --n-sources 6000 --n-per-example 8 \
    --model "Qwen/Qwen2.5-1.5B-Instruct" \
    --temperature 1.0 --batch-size 48 \
    --cap 10 --gpu "$GPU" --out "$NATURAL"

# If the 1.5B model failed the audit, try the 7B. Disk permitting: it is about
# 15 GB and there were 19 GB free on 2026-11-17, so this is checked not assumed.
if [ "$DRY_RUN" != "1" ] && [ ! -f "$NATURAL" ]; then
  AVAIL_G="$(df -BG --output=avail "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9')"
  if [ -n "${AVAIL_G:-}" ] && [ "$AVAIL_G" -ge 20 ]; then
    echo "stage 1 produced nothing; retrying with the 7B model ($AVAIL_G GB free)"
    stage 1 "natural corpus, retry with Qwen2.5-7B-Instruct" "$NATURAL" \
      python -u "$MAKENAT" \
        --n-sources 3000 --n-per-example 6 \
        --model "Qwen/Qwen2.5-7B-Instruct" \
        --temperature 1.0 --batch-size 16 \
        --cap 10 --gpu "$GPU" --out "$NATURAL"
  else
    echo "stage 1 produced nothing and only ${AVAIL_G:-?} GB free, so the 7B"
    echo "retry is skipped. Stages 2 and 4 will be skipped too."
  fi
fi

# The rewriter has done its job the moment the corpus file exists. Nothing
# downstream reads it: stages 2 to 7 train on the JSONL. On a 6 GB disk that is
# about 3 GB back, which is the difference between stage 6 fitting and not.
if [ -f "$NATURAL" ] || [ "$DRY_RUN" = "1" ]; then
  drop_model "Qwen2.5-1.5B-Instruct"
fi

# --------------------------------------------------------------------------
# STAGE 2: the headline experiment, frozen arms x three conditions
# --------------------------------------------------------------------------
# Cheap and decisive, so it runs before anything expensive. Nine combinations,
# all scored on the held-out TEST half. The question: does training on natural
# phrasing narrow the +0.2315 frame/free gap? If it does not, the gap belongs
# to the task rather than the training distribution, which rules out the
# cheapest explanation and is worth knowing before a day of fine-tuning.
if [ -f "$NATURAL" ] || [ "$DRY_RUN" = "1" ]; then
  for COND in template both natural; do
    EXTRA=""
    [ "$COND" = "template" ] || EXTRA="--natural-corpus $NATURAL"
    stage 2 "frozen arms, train-on=$COND, scored on TEST" \
      "$OUT/frozen-$COND.json" \
      P --arms tfidf,hashed,encoder,decoder --layer decoder=26 --pooling decoder=mean \
        --handwritten-split test --train-on "$COND" $EXTRA \
        --out "$OUT/frozen-$COND.json"
  done
else
  echo "STAGE 2 skipped: no natural corpus at $NATURAL"; echo
fi

# --------------------------------------------------------------------------
# STAGE 3: the causal control, a DELIBERATELY leaking corpus
# --------------------------------------------------------------------------
# The best experiment here, and it is cheap.
#
# Everything so far is correlational: the templates leak the label through
# their opening, and there is a 23-point frame/free gap. This intervenes. A
# corpus is built with the leak left in on purpose, --allow-leak writes it
# despite the audit, and the router trains on it.
#
# The prediction is specific: a leaking training corpus should REPRODUCE the
# gap, because the router can satisfy its training objective by reading the
# opening and never learns to read the question. If stage 2 shrinks the gap and
# this restores it, the leak is shown to be the cause rather than a
# correlate. If both shrink it, the explanation is something else and the
# natural-phrasing result means less than it appears to.
#
# It also validates the measure itself. The NMI diagnostic says this corpus is
# bad; if accuracy agrees, the diagnostic is measuring something real.
# TWO BUGS LIVED HERE AND BOTH DESTROYED DATA.
#
# This check was meant to remove a leaky corpus built before --require-labels
# existed. It greped the stats sidecar for '"require_labels": 1', but the
# sidecar records the configuration as a STRING ("...-req1"), so that field
# never existed and the grep never matched. It therefore deleted the corpus
# unconditionally, including one correctly built moments earlier.
#
# And it sat at the top level instead of inside the stage, so it ran even when
# stage 3 was excluded. On 2026-11-27 a run with STAGES="6" deleted the leaky
# control corpus that stage 3 had built, after it had already been measured.
#
# Now: guarded by the stage filter, matching a field that is actually written,
# and it MOVES rather than deletes, because a corpus costs GPU time to make and
# nothing here is worth losing to a pattern typo.
case " $STAGES " in
  *" 3 "*)
    if [ "$DRY_RUN" != "1" ] && [ -f "$LEAKY" ] \
       && ! grep -q '"require_labels_used": 1' "${LEAKY}.stats.json" 2>/dev/null; then
      echo "setting aside a leaky corpus with no recorded require_labels=1"
      mkdir -p "$ART/natural/superseded"
      mv -f "$LEAKY" "$ART/natural/superseded/" 2>/dev/null || true
      mv -f "${LEAKY}.stats.json" "$ART/natural/superseded/" 2>/dev/null || true
    fi
    ;;
esac

stage 3 "leaking control corpus (built to fail the audit)" "$LEAKY" \
  python -u "$MAKENAT" \
    --n-sources 6000 --n-per-example 8 \
    --model "Qwen/Qwen2.5-1.5B-Instruct" \
    --temperature 0.3 --batch-size 48 \
    --cap 100000 --require-labels 1 \
    --gpu "$GPU" --allow-leak --min-gap-closed 0 \
    --out "$LEAKY"

# Three settings produce the leak, and the third is the one that matters.
# Low temperature makes a near-greedy rewriter reach for the same opening every
# time. The cap is effectively disabled. And --require-labels 1 switches OFF
# the cross-label requirement, which is what removes the leak in stage 1.
#
# Without that last flag this stage would quietly build a CLEAN corpus and the
# control would show nothing, because the de-leaking filter added on
# 2026-11-26 is strong enough to fix even a deliberately leaking rewriter. The
# control has to opt out of the fix it exists to validate.
if [ -f "$LEAKY" ] || [ "$DRY_RUN" = "1" ]; then
  stage 3 "frozen arms trained on the LEAKING corpus, scored on TEST" \
    "$OUT/frozen-leaky.json" \
    P --arms tfidf,hashed,encoder,decoder --layer decoder=26 --pooling decoder=mean \
      --handwritten-split test --train-on natural --natural-corpus "$LEAKY" \
      --out "$OUT/frozen-leaky.json"
fi

# --------------------------------------------------------------------------
# STAGE 4: LoRA configuration search, on DEV only
# --------------------------------------------------------------------------
# On the dev half, because the 2026-11-18 grid chose the best of six
# configurations on the same questions it reported and the resulting p=0.035
# did not survive a correction for six tests. Selection happens here; stage 4
# reports.
for SPEC in "8 1e-4" "8 2e-4" "16 1e-4" "16 2e-4" "32 1e-4" "32 2e-4" "64 2e-4"; do
  set -- $SPEC; R="$1"; LR="$2"
  stage 4 "LoRA dev search r=$R lr=$LR" "$DEVGRID/r$R-lr$LR.json" \
    P --arms finetune --handwritten-split dev \
      --ft-model "Qwen/Qwen2.5-1.5B" --ft-mode lora \
      --ft-rank "$R" --ft-lr "$LR" --ft-epochs 3 \
      --out "$DEVGRID/r$R-lr$LR.json"
done

# --------------------------------------------------------------------------
# STAGE 5: the chosen configuration x three conditions, reported on TEST
# --------------------------------------------------------------------------
PICKED=""
if [ "$DRY_RUN" = "1" ]; then
  PICKED="--ft-model Qwen/Qwen2.5-1.5B --ft-mode lora --ft-rank 32 --ft-lr 2e-4 --ft-epochs 3"
  echo "DRY RUN: pretending the dev search picked: $PICKED"; echo
elif [ -n "$(ls -A "$DEVGRID" 2>/dev/null)" ]; then
  if PICKED="$(python "$PICK" "$DEVGRID" --print flags 2>"$LOGS/pick.err")"; then
    echo "dev search picked: $PICKED"
    python "$PICK" "$DEVGRID" | tee "$LOGS/pick.log" | sed 's/^/    /'
    echo
  else
    echo "could not pick a configuration from $DEVGRID:"; sed 's/^/    /' "$LOGS/pick.err"
    PICKED=""
  fi
fi

if [ -n "$PICKED" ] && { [ -f "$NATURAL" ] || [ "$DRY_RUN" = "1" ]; }; then
  for COND in template both natural; do
    EXTRA=""
    [ "$COND" = "template" ] || EXTRA="--natural-corpus $NATURAL"
    stage 5 "LoRA (chosen on dev), train-on=$COND, reported on TEST" \
      "$OUT/lora-$COND.json" \
      P --arms finetune --handwritten-split test \
        --train-on "$COND" $EXTRA $PICKED \
        --out "$OUT/lora-$COND.json"
  done
else
  echo "STAGE 5 skipped: no chosen configuration or no natural corpus"; echo
fi

# --------------------------------------------------------------------------
# STAGE 6: does a bigger decoder help?
# --------------------------------------------------------------------------
# The architectural thesis is "one decoder, two roles": one frozen Qwen
# supplying both router features and narration. At 1.5B the frozen decoder does
# not beat a bag of words out of sample (+0.0203, interval spanning zero). This
# asks whether that is a capacity limit or the wrong idea. Smallest first, so a
# disk or memory problem costs the cheapest run rather than the dearest.
# Two steps per model size, and the split between them is the point. A layer
# sweep IS a selection: 29 correlated tests, and taking its maximum on the
# reported half is how findings/008 produced a +0.158 that fell to +0.020 once
# the layer was chosen on separate data. So each size sweeps on DEV,
# best_layer.py applies a fixed rule, and TEST is scored once at that layer.
for M in "Qwen/Qwen2.5-0.5B" "Qwen/Qwen2.5-1.5B" "Qwen/Qwen2.5-3B"; do
  TAG="$(basename "$M")"
  DEVSWEEP="$DEVGRID/scale-$TAG-dev.json"
  stage 6 "decoder scale $TAG, layer sweep on DEV" "$DEVSWEEP" \
    P --arms decoder --model "$M" --layers all --pooling decoder=mean \
      --handwritten-split dev --out "$DEVSWEEP"

  BEST_LAYER=""
  if [ "$DRY_RUN" = "1" ]; then
    BEST_LAYER=14
  elif [ -f "$DEVSWEEP" ]; then
    BEST_LAYER="$(python "$BESTLAYER" "$DEVSWEEP" 2>>"$LOGS/best_layer.err")" || BEST_LAYER=""
  fi

  if [ -n "$BEST_LAYER" ]; then
    echo "  $TAG: the dev sweep picked layer $BEST_LAYER (best worst-cell)"
    python "$BESTLAYER" "$DEVSWEEP" --table 2>/dev/null | sed 's/^/      /' || true
    stage 6 "decoder scale $TAG at layer $BEST_LAYER, reported on TEST" \
      "$OUT/scale-$TAG.json" \
      P --arms decoder --model "$M" --layer "$BEST_LAYER" \
        --pooling decoder=mean --handwritten-split test \
        --out "$OUT/scale-$TAG.json"
    # Freed once its two runs are done, so each size needs room for itself
    # rather than for the whole curve at once. 1.5B is exempt: the LoRA stages
    # and the stage 7 headline both use it.
    [ "$TAG" = "Qwen2.5-1.5B" ] || drop_model "$TAG"
  else
    echo "  $TAG: no best layer could be read from the dev sweep; TEST skipped"
  fi
done

# --------------------------------------------------------------------------
# STAGE 7: tighten the headline
# --------------------------------------------------------------------------
# Whatever time is left goes into more seeds on the one comparison the
# presentation leads with, so its interval is as narrow as the budget allows.
stage 7 "headline at 200 seeds, TEST" "$OUT/headline-200seeds.json" \
  python -u "$PROBE" --gpu "$GPU" --seeds 200 \
    --arms tfidf,hashed,encoder,decoder --layer decoder=26 --pooling decoder=mean \
    --handwritten-split test --out "$OUT/headline-200seeds.json"

# --------------------------------------------------------------------------
# STAGE 8: is a bigger rewriter a better rewriter?
# --------------------------------------------------------------------------
# Two reasons this is worth the disk.
#
# First, insurance. Stage 1 may fail its audit: the 1.5B instruct model may not
# restructure a question so much as reword its opening, which is exactly the
# shallow-rewrite failure the n=3 signature check catches. If so, stages 2 and
# 5 have no corpus and the 7B becomes the whole experiment rather than a
# comparison.
#
# Second, it is a result either way. "How good does the rewriter have to be"
# is the first question anyone will ask about generating your own training
# distribution, and two points on that curve answer it.
#
# Disk-gated at 20 GB, because the 7B weights are about 15 GB and there were
# 19 GB free on 2026-11-17. Checked, not assumed.
AVAIL_G="$(df -BG --output=avail "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9')"
if [ "$DRY_RUN" = "1" ] || { [ -n "${AVAIL_G:-}" ] && [ "$AVAIL_G" -ge 20 ]; }; then
  stage 8 "natural corpus from Qwen2.5-7B-Instruct" "$NATURAL7B" \
    python -u "$MAKENAT" \
      --n-sources 3000 --n-per-example 6 \
      --model "Qwen/Qwen2.5-7B-Instruct" \
      --temperature 1.0 --batch-size 16 \
      --cap 10 --gpu "$GPU" --out "$NATURAL7B"

  if [ -f "$NATURAL7B" ] || [ "$DRY_RUN" = "1" ]; then
    stage 8 "frozen arms on the 7B corpus, scored on TEST" \
      "$OUT/frozen-natural7b.json" \
      P --arms tfidf,hashed,encoder,decoder --layer decoder=26 --pooling decoder=mean \
        --handwritten-split test --train-on natural \
        --natural-corpus "$NATURAL7B" --out "$OUT/frozen-natural7b.json"
  fi
else
  echo "STAGE 8 skipped: ${AVAIL_G:-?} GB free, under the 20 GB the 7B needs"
  echo
fi

# --------------------------------------------------------------------------
# STAGE 9: the 7B scale point for the decoder
# --------------------------------------------------------------------------
# The last point on the "does scale rescue the frozen decoder" curve, and the
# one that makes the answer defensible. 0.5B to 3B spans about 6x; adding 7B
# spans 14x. If the frozen decoder still does not beat a bag of words at 7B,
# "one decoder, two roles" is not a capacity problem, and that is a conclusion
# worth stating rather than hedging.
#
# Last because it is the dearest and the least decisive. If the deadline eats
# it, nothing else is lost.
#
# GATED AT 35 GB, NOT 20, AND THE REASON MATTERS. Stage 8 downloads
# Qwen2.5-7B-Instruct and this stage downloads Qwen2.5-7B. Those are different
# checkpoints, about 15 GB each, so running both needs roughly 30 GB plus room
# to work. A 20 GB gate checked independently would start both and run out of
# disk partway through the second, losing the first as well.
#
# When only one 7B fits, stage 8 is the one to keep: the rewriter result is
# load-bearing for the main experiment, and it is the fallback if the 1.5B
# rewriter fails its audit. This stage only completes a curve.
#
# Reusing the Instruct checkpoint here to save the download was the tempting
# shortcut and it is wrong. The 0.5B, 1.5B and 3B points are all base models,
# so a 7B instruct point would confound scale with instruction tuning, and the
# curve would stop answering the question it was built to answer.
AVAIL_NOW_G="$(df -BG --output=avail "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9')"
if [ "$DRY_RUN" = "1" ] || { [ -n "${AVAIL_NOW_G:-}" ] && [ "$AVAIL_NOW_G" -ge 35 ]; }; then
  M7="Qwen/Qwen2.5-7B"
  DEV7="$DEVGRID/scale-Qwen2.5-7B-dev.json"
  stage 9 "decoder scale 7B, layer sweep on DEV" "$DEV7" \
    P --arms decoder --model "$M7" --layers all --pooling decoder=mean \
      --handwritten-split dev --out "$DEV7"

  BEST7=""
  if [ "$DRY_RUN" = "1" ]; then
    BEST7=18
  elif [ -f "$DEV7" ]; then
    BEST7="$(python "$BESTLAYER" "$DEV7" 2>>"$LOGS/best_layer.err")" || BEST7=""
  fi
  if [ -n "$BEST7" ]; then
    echo "  7B: the dev sweep picked layer $BEST7"
    stage 9 "decoder scale 7B at layer $BEST7, reported on TEST" \
      "$OUT/scale-Qwen2.5-7B.json" \
      P --arms decoder --model "$M7" --layer "$BEST7" \
        --pooling decoder=mean --handwritten-split test \
        --out "$OUT/scale-Qwen2.5-7B.json"
  else
    echo "  7B: no best layer readable from the dev sweep; TEST skipped"
  fi
else
  echo "STAGE 9 skipped: ${AVAIL_NOW_G:-?} GB free, under the 35 GB needed for a"
  echo "  SECOND 7B checkpoint (stage 8 already took one). Stage 8 is the"
  echo "  better use of the disk, so this is the right thing to drop."
  echo
fi

# --------------------------------------------------------------------------
echo "=============================================================="
echo "BREAK RUN DONE"
echo "=============================================================="
echo "  stages run      $STAGE_RUN"
echo "  stages skipped  $STAGE_SKIP"
echo "  stages failed   $STAGE_FAIL"
echo "  $(time_left) min were left on the clock"
echo
echo "  reports   $OUT"
echo "  dev grid  $DEVGRID"
echo "  logs      $LOGS"
echo
echo "to read the results:"
echo "  python $PROBE --summarize $OUT"
echo "  python $PICK $DEVGRID"
echo
if [ "$STAGE_FAIL" -gt 0 ]; then
  echo "  $STAGE_FAIL stage(s) failed; their logs are in $LOGS"
fi
echo "re-running this script resumes at the first stage with no output."

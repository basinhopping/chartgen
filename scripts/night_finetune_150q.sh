#!/usr/bin/env bash
# The fine-tuned arm over a small grid, evaluated on the 150 hand-written
# questions. One config at a time, most decisive first, with a deadline.
#
#   GPU=0 bash scripts/night_finetune_150q.sh
#   GPU=0 SEEDS=5 DRY_RUN=1 bash scripts/night_finetune_150q.sh   # print only
#
# Sharded across GPUs. Every shard must be given the SAME OUTDIR so that one
# --summarize reads the whole grid rather than a third of it:
#
#   D=artifacts/handwritten/night-$(date +%Y%m%dT%H%M%S)
#   for i in 0 1 2; do
#     GPU=$i SHARD=$i NSHARDS=3 OUTDIR=$D bash scripts/night_finetune_150q.sh &
#   done; wait
#
# Shard k takes configs k, k+NSHARDS, k+2*NSHARDS and so on. Because CONFIGS is
# ordered most-decisive-first, striding this way puts one of the first few
# configs on every GPU, so a shard that dies still leaves the decisive work
# covered by the others. Contiguous blocks would put all the cheap exploratory
# configs on one card and all the decisive ones on another.
#
# Parallel shards are safe: each writes its own report JSON under OUTDIR and the
# probe holds its feature banks in memory, so there is no shared file to race
# on. They do share the HuggingFace cache, which is read-only here.
#
# WHY A SHELL DRIVER AND NOT A SWEEP CONFIG. `chartgen.cli sweep` evaluates on
# the generated corpus's template-disjoint test split, which is the right target
# for the layer and pooling sweeps and the wrong one here. The question tonight
# is how the fine-tuned arm does on the HAND-WRITTEN set, and
# scripts/handwritten_probe.py is the only thing that trains on the corpus and
# evaluates there. So the grid is a loop over that script rather than a yaml the
# sweep runner would quietly point at the wrong test set.
#
# WHY ONE CONFIG PER PROCESS. Each config loads the backbone, adapts it and
# throws it away. Holding six adapted copies in one process to save six model
# loads would trade about four minutes of load time for a much better chance of
# running out of memory at 3am with nobody watching.
set -uo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GPU="${GPU:?set GPU, e.g. GPU=0}"
SEEDS="${SEEDS:-25}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B}"
LAYER="${LAYER:-14}"
DRY_RUN="${DRY_RUN:-0}"
NSHARDS="${NSHARDS:-1}"
SHARD="${SHARD:-0}"
STAMP="$(date '+%Y%m%dT%H%M%S')"
# OUTDIR is overridable so sharded launches can share one directory. Without
# that, three shards write three timestamped directories and --summarize shows
# a third of the grid while looking complete.
OUTDIR="${OUTDIR:-artifacts/handwritten/night-${STAMP}}"
LOGDIR="artifacts/logs"
mkdir -p "$OUTDIR" "$LOGDIR"

case "$NSHARDS" in ''|*[!0-9]*) echo "NSHARDS must be a positive integer" >&2; exit 1 ;; esac
case "$SHARD"   in ''|*[!0-9]*) echo "SHARD must be a non-negative integer" >&2; exit 1 ;; esac
[ "$NSHARDS" -ge 1 ] || { echo "NSHARDS must be >= 1" >&2; exit 1; }
[ "$SHARD" -lt "$NSHARDS" ] || {
  echo "SHARD=$SHARD is out of range for NSHARDS=$NSHARDS (use 0..$((NSHARDS-1)))" >&2
  exit 1; }

# Work whether or not the package is pip-installed in the active venv. On the
# node it is installed editable and this is redundant; from a bare checkout it
# is the difference between running and refusing to start.
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}src"

# Step around another user's CUDA MPS server.
#
# The research node runs a root-owned nvidia-cuda-mps-control daemon, and other
# users start MPS servers under it. When one is up, a CUDA client connects to
# the MPS control pipe in /tmp/nvidia-mps instead of creating its own context,
# and if that server belongs to someone else or is in a bad state the client
# BLOCKS FOREVER rather than erroring. torch.cuda.is_available() simply never
# returns, while nvidia-smi reports four idle, healthy GPUs. That cost an hour
# on 2026-11-17.
#
# Pointing at an empty pipe directory makes this process find no MPS daemon and
# create a normal context. Compute Mode is Default on these cards, so a
# non-MPS process runs alongside MPS ones fine. This touches nothing belonging
# to the other user: it changes only where OUR client looks. Never stop or kill
# a daemon you do not own on a shared node.
#
# Override MPS_BYPASS_DIR only to deliberately opt back in to MPS.
# $USER is not guaranteed to be exported under `set -u`, notably from cron and
# some tmux contexts, so derive it rather than assume it.
WHO="${USER:-${LOGNAME:-$(id -un 2>/dev/null || echo unknown)}}"
MPS_BYPASS_DIR="${MPS_BYPASS_DIR:-/tmp/nomps-$WHO}"
mkdir -p "$MPS_BYPASS_DIR" 2>/dev/null || true
export CUDA_MPS_PIPE_DIRECTORY="$MPS_BYPASS_DIR"

# Resolve the stop time from the project's own policy rather than hardcoding a
# clock time here, so this agrees with run_batch.sh and stop_all.sh.
STOP_AT="$(python - <<'PYEOF' 2>/dev/null
try:
    from chartgen.experiment.deadline import Deadline
    print(Deadline.from_policy().stop_at.isoformat())
except Exception:
    print("")
PYEOF
)"
if [ -z "$STOP_AT" ]; then
  echo "could not resolve the deadline policy; refusing to start an unbounded" >&2
  echo "overnight run. Fix chartgen.experiment.deadline or set it by hand." >&2
  exit 1
fi
STOP_EPOCH="$(date -d "$STOP_AT" +%s 2>/dev/null)" || {
  echo "could not parse deadline '$STOP_AT'" >&2; exit 1; }

# Most decisive first. rank 16 at 2e-4 is the configuration the smoke test
# exercises, so it is the one whose cost is known; if the night is truncated
# after one config, that is the one worth having.
CONFIGS=(
  "16 2e-4"
  "8  2e-4"
  "32 2e-4"
  "16 1e-4"
  "8  1e-4"
  "32 1e-4"
)

MINE=()
for i in "${!CONFIGS[@]}"; do
  if [ $(( i % NSHARDS )) -eq "$SHARD" ]; then MINE+=("${CONFIGS[$i]}"); fi
done

echo "=============================================================="
echo "fine-tuned arm on the 150 hand-written questions"
echo "  gpu          $GPU"
echo "  model        $MODEL"
echo "  seeds        $SEEDS"
echo "  decoder layer for the frozen comparison arm: $LAYER"
echo "  shard        $SHARD of $NSHARDS"
echo "  configs      ${#MINE[@]} of ${#CONFIGS[@]} total"
echo "  deadline     $STOP_AT"
echo "  mps bypass   $CUDA_MPS_PIPE_DIRECTORY"
echo "  out          $OUTDIR"
echo "=============================================================="
echo

if [ "${#MINE[@]}" -eq 0 ]; then
  echo "nothing assigned to this shard; exiting without claiming the GPU"
  exit 0
fi

# A grid that cannot reach CUDA should say so in 60 seconds, not stall until the
# deadline and report six skipped configs in the morning.
if [ "$DRY_RUN" = "1" ]; then
  echo "dry run: skipping the CUDA preflight"
else
  if ! timeout 60 python -u -c "
import sys, torch
if not torch.cuda.is_available():
    sys.exit('cuda not available')
" 2>&1; then
    echo "REFUSING TO RUN: no usable CUDA device (see the MPS note at the top of" >&2
    echo "this script; another user's MPS server makes CUDA init hang)." >&2
    exit 1
  fi
  echo "cuda reachable"
fi
echo

DONE=0
SKIPPED=0
for cfg in "${MINE[@]}"; do
  read -r RANK LR <<<"$cfg"
  NOW="$(date +%s)"
  LEFT=$(( (STOP_EPOCH - NOW) / 60 ))
  TAG="r${RANK}-lr${LR}"
  OUT="$OUTDIR/${TAG}.json"

  if [ "$NOW" -ge "$STOP_EPOCH" ]; then
    echo "[$TAG] deadline passed, skipping this and everything after it"
    SKIPPED=$(( SKIPPED + 1 ))
    continue
  fi

  echo "--------------------------------------------------------------"
  echo "[$TAG] starting, ${LEFT} min to the deadline"
  echo "--------------------------------------------------------------"

  # The flags take dashes, not underscores. argparse matches the option string
  # exactly, so --ft_rank would be rejected as unrecognised after the backbone
  # had already loaded.
  CMD=(python scripts/handwritten_probe.py
       --arms finetune
       --seeds "$SEEDS"
       --gpu "$GPU"
       --ft-model "$MODEL"
       --ft-mode lora
       --ft-rank "$RANK"
       --ft-lr "$LR"
       --ft-epochs 3
       --out "$OUT")

  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY RUN: ${CMD[*]}"
    DONE=$(( DONE + 1 ))
    continue
  fi

  if "${CMD[@]}" 2>&1 | tee "$LOGDIR/night-${STAMP}-${TAG}.log"; then
    echo "[$TAG] ok -> $OUT"
    DONE=$(( DONE + 1 ))
  else
    # A failed config is not a reason to abandon the night. Non-convergence on
    # one learning rate is a result, and the next config may well converge.
    echo "[$TAG] FAILED, continuing to the next config"
  fi
  echo
done

echo "=============================================================="
echo "shard $SHARD of $NSHARDS finished: $DONE config(s) run, $SKIPPED skipped at the deadline"
echo "results in $OUTDIR"
echo
echo "to tabulate:"
echo "  python scripts/handwritten_probe.py --summarize $OUTDIR"
echo "=============================================================="

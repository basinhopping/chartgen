#!/usr/bin/env bash
# One sweep shard, pinned to one GPU. This is the script a tmux window runs.
#
#   ./run_shard.sh <gpu_index> <shard_index> <n_shards> <sweep_config.yaml>
#
# GPU index and shard index are SEPARATE arguments, which matters whenever the
# GPUs available are not 0..N-1. Running alone on GPU 2 is
# "gpu 2, shard 0 of 1", not "shard 2", and conflating the two would make the
# worker skip every configuration whose id does not hash to 2 while believing
# three other workers were covering the rest. Nothing would error; the sweep
# would just quietly run a quarter of the grid.
#
# Three things this guarantees, because the node is shared:
#   1. It stops at the morning cutoff. The Python sweep checks the deadline at
#      run boundaries; the watchdog here is the backstop if that never happens.
#   2. It leaves nothing behind. The EXIT trap kills the process group, so a
#      stopped run never leaves a process pinning GPU memory.
#   3. It logs to a file, so a tmux window scrolling away loses nothing.
set -uo pipefail

GPU="${1:?usage: run_shard.sh <gpu_index> <shard_index> <n_shards> <config.yaml>}"
SHARD="${2:?usage: run_shard.sh <gpu_index> <shard_index> <n_shards> <config.yaml>}"
N_SHARDS="${3:?usage: run_shard.sh <gpu_index> <shard_index> <n_shards> <config.yaml>}"
CONFIG="${4:?usage: run_shard.sh <gpu_index> <shard_index> <n_shards> <config.yaml>}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

STAMP="$(date '+%Y%m%dT%H%M%S')"
LOG_DIR="artifacts/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/sweep-gpu${GPU}-shard${SHARD}-${STAMP}.log"

set -m   # own process group, so the trap can take down children

cleanup() {
  local code=$?
  echo "" | tee -a "$LOG"
  echo "[$(date '+%H:%M:%S')] cleanup: shutting down gpu $GPU shard $SHARD (exit $code)" | tee -a "$LOG"
  if [ -n "${CHILD_PID:-}" ]; then
    kill -TERM "-$CHILD_PID" 2>/dev/null || kill -TERM "$CHILD_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$CHILD_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "-$CHILD_PID" 2>/dev/null || true
  fi
  [ -n "${WATCHDOG_PID:-}" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  # Confirm this shard is off its GPU. The whole point of the trap.
  if command -v nvidia-smi >/dev/null 2>&1; then
    MINE=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
           | while read -r p; do
               p="${p%,}"; [ -z "$p" ] && continue
               [ "$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')" = "$(whoami)" ] && echo "$p"
             done | wc -l)
    echo "[$(date '+%H:%M:%S')] your remaining GPU processes (all GPUs): $MINE" | tee -a "$LOG"
  fi
  echo "[$(date '+%H:%M:%S')] log: $LOG" | tee -a "$LOG"
  exit "$code"
}
trap cleanup EXIT INT TERM

{
  echo "============================================================"
  echo "chartgen sweep shard"
  echo "  host        $(hostname)"
  echo "  started     $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "  gpu         $GPU"
  echo "  shard       $SHARD of $N_SHARDS"
  echo "  config      $CONFIG"
  echo "============================================================"
} | tee -a "$LOG"

if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
  echo "activated .venv" | tee -a "$LOG"
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false

if [ -z "${CHARTGEN_STOP_AT:-}" ] && [ -z "${CHARTGEN_NO_DEADLINE:-}" ]; then
  CHARTGEN_STOP_AT="$(python - <<'PYEOF'
from chartgen.experiment.deadline import Deadline
print(Deadline.from_policy().stop_at.isoformat())
PYEOF
)"
  export CHARTGEN_STOP_AT
fi
echo "deadline  CHARTGEN_STOP_AT=${CHARTGEN_STOP_AT:-<none>}" | tee -a "$LOG"

# Backstop in case the Python-level deadline check is never reached (a hang
# inside a single run). 20 minutes of grace past the cutoff, then TERM.
if [ -n "${CHARTGEN_STOP_AT:-}" ]; then
  (
    TARGET=$(python -c "
import datetime, zoneinfo
t = datetime.datetime.fromisoformat('${CHARTGEN_STOP_AT}')
if t.tzinfo is None: t = t.replace(tzinfo=zoneinfo.ZoneInfo('America/Los_Angeles'))
now = datetime.datetime.now(t.tzinfo)
print(max(0, int((t - now).total_seconds()) + 1200))
" 2>/dev/null || echo 0)
    [ "${TARGET:-0}" -le 0 ] && exit 0
    sleep "$TARGET"
    echo "[$(date '+%H:%M:%S')] WATCHDOG: past cutoff + 20m grace, forcing shutdown" | tee -a "$LOG"
    kill -TERM "$$" 2>/dev/null || true
  ) &
  WATCHDOG_PID=$!
fi

python -u -m chartgen.cli sweep "$CONFIG" \
    --shard "$SHARD" --n-shards "$N_SHARDS" 2>&1 | tee -a "$LOG" &
CHILD_PID=$!
wait "$CHILD_PID"
STATUS=$?

echo "" | tee -a "$LOG"
echo "[$(date '+%H:%M:%S')] sweep exited with status $STATUS" | tee -a "$LOG"
exit "$STATUS"

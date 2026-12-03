#!/usr/bin/env bash
# Launch a batch: one tmux window per claimed GPU, all on the same sweep.
#
#   GPUS=2       ./launch_night.sh configs/sweeps/layer_sweep.yaml
#   GPUS=0,1,2,3 ./launch_night.sh configs/sweeps/layer_sweep.yaml
#
# GPUS is an explicit list, not a count, because the free GPUs on a shared node
# are not reliably 0..N-1. Shard indices are assigned 0..N-1 across however many
# GPUs you listed, so "GPUS=2" runs shard 0 of 1 on GPU 2 and covers the whole
# grid rather than a quarter of it.
#
# Preflight gates the launch, scoped to the GPUs you claim. Another user on a
# GPU you did not claim is fine and does not block you.
set -euo pipefail

CONFIG="${1:?usage: GPUS=<list> launch_night.sh <sweep_config.yaml>}"
GPUS="${GPUS:?set GPUS, e.g. GPUS=2 or GPUS=0,1,2,3}"
SESSION="${SESSION:-chartgen}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

[ -f "$CONFIG" ] || { echo "no such sweep config: $CONFIG" >&2; exit 1; }
command -v tmux >/dev/null 2>&1 || { echo "tmux not found" >&2; exit 1; }

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
N_SHARDS="${#GPU_LIST[@]}"
[ "$N_SHARDS" -gt 0 ] || { echo "GPUS parsed to an empty list" >&2; exit 1; }

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Attach with:"
  echo "    tmux attach -t $SESSION"
  echo "Or stop it first:  ./tasks.sh stop"
  exit 1
fi

echo "running preflight for GPU(s) $GPUS ..."
if ! GPUS="$GPUS" bash scripts/node/preflight.sh; then
  echo
  echo "preflight failed; not launching. Fix the problems above and rerun."
  exit 1
fi

# One deadline for the whole batch, resolved once here so every window agrees
# even though they start a second apart.
STOP_AT="$(python - <<'PYEOF'
from chartgen.experiment.deadline import Deadline
print(Deadline.from_policy().stop_at.isoformat())
PYEOF
)"
echo
echo "batch deadline: $STOP_AT"
echo "launching $N_SHARDS shard(s) of $CONFIG across GPU(s) $GPUS"

for i in "${!GPU_LIST[@]}"; do
  gpu="${GPU_LIST[$i]}"
  window="gpu$gpu"
  if [ "$i" -eq 0 ]; then
    tmux new-session -d -s "$SESSION" -n "$window"
  else
    tmux new-window -t "$SESSION" -n "$window"
  fi
  tmux send-keys -t "$SESSION:$window" \
    "cd '$REPO_ROOT' && export CHARTGEN_STOP_AT='$STOP_AT' && bash scripts/node/run_shard.sh $gpu $i $N_SHARDS '$CONFIG'" C-m
  echo "  window $window -> gpu $gpu, shard $i of $N_SHARDS"
done

# A monitor window, so checking on the batch does not mean cycling windows.
# Shows only the claimed GPUs, so another user's full GPU is not alarming.
tmux new-window -t "$SESSION" -n "watch"
tmux send-keys -t "$SESSION:watch" \
  "cd '$REPO_ROOT' && watch -n 30 'nvidia-smi -i $GPUS --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader; echo; echo \"runs recorded: \$(( \$(wc -l < artifacts/runs/index.csv 2>/dev/null || echo 1) - 1 ))\"; echo; tail -n 4 artifacts/runs/index.csv 2>/dev/null'" C-m

echo
echo "launched. Useful commands:"
echo "    tmux attach -t $SESSION           attach (ctrl-b then d to DETACH)"
echo "    tmux select-window -t $SESSION:watch"
echo "    tail -f artifacts/logs/sweep-gpu${GPU_LIST[0]}-*.log"
echo "    ./tasks.sh stop                   stop everything cleanly"

#!/usr/bin/env bash
# Stop every chartgen job and confirm its GPUs are released.
#
#   ./stop_all.sh            # stops chartgen, reports on all GPUs
#   GPUS=2 ./stop_all.sh     # stops chartgen, judges only GPU 2
#
# Scoped on purpose. This only ever targets chartgen: the tmux session named
# `chartgen` and processes matching `chartgen.cli`. Work from another project on
# another GPU is left running and is NOT treated as a failure, because you are
# very likely running research work on a different GPU at the same time and a
# "stop" that nukes it, or that exits non-zero because it is still there, is
# worse than useless.
#
# Completed runs are already in artifacts/runs/, so stopping mid-sweep loses at
# most the configuration in flight. The sweep resumes from the registry.
set -uo pipefail

SESSION="${SESSION:-chartgen}"
ME="$(whoami)"

echo "stopping chartgen jobs for $ME on $(hostname)"
[ -n "${GPUS:-}" ] && echo "  judging GPU(s): $GPUS (other GPUs reported only)"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "  sending SIGINT to each window (lets the cleanup traps run)"
  for w in $(tmux list-windows -t "$SESSION" -F '#{window_name}'); do
    tmux send-keys -t "$SESSION:$w" C-c 2>/dev/null || true
  done
  sleep 6
  echo "  killing tmux session '$SESSION'"
  tmux kill-session -t "$SESSION" 2>/dev/null || true
else
  echo "  no tmux session named '$SESSION'"
fi

# Only chartgen processes. Deliberately narrow.
PIDS=$(pgrep -u "$ME" -f "chartgen.cli" 2>/dev/null || true)
if [ -n "$PIDS" ]; then
  echo "  remaining chartgen processes: $PIDS"
  kill -TERM $PIDS 2>/dev/null || true
  sleep 5
  STILL=$(pgrep -u "$ME" -f "chartgen.cli" 2>/dev/null || true)
  if [ -n "$STILL" ]; then
    echo "  forcing: $STILL"
    kill -KILL $STILL 2>/dev/null || true
  fi
else
  echo "  no stray chartgen processes"
fi

echo
echo "GPU state:"
PROBLEM=0
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
             --format=csv,noheader | sed 's/^/  /'

  declare -A UUID2IDX=()
  while IFS=, read -r idx uuid; do
    idx="$(echo "$idx" | tr -d ' ')"; uuid="$(echo "$uuid" | tr -d ' ')"
    [ -n "$uuid" ] && UUID2IDX["$uuid"]="$idx"
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null)

  SCOPE=",${GPUS:-},"
  MINE_SCOPED=0; MINE_OTHER=0
  while IFS=, read -r uuid pid mem; do
    uuid="$(echo "$uuid" | tr -d ' ')"; pid="$(echo "$pid" | tr -d ' ')"
    mem="$(echo "$mem" | sed 's/^ *//')"
    [ -z "$pid" ] && continue
    [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = "$ME" ] || continue
    gpu="${UUID2IDX[$uuid]:-?}"
    cmd="$(ps -o args= -p "$pid" 2>/dev/null | cut -c1-60)"
    if [ -z "${GPUS:-}" ] || case "$SCOPE" in *",$gpu,"*) true ;; *) false ;; esac; then
      echo "  STILL ON GPU $gpu: pid $pid ($mem) $cmd"
      MINE_SCOPED=$((MINE_SCOPED+1))
    else
      echo "  (other project, left alone) gpu $gpu pid $pid ($mem) $cmd"
      MINE_OTHER=$((MINE_OTHER+1))
    fi
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null)

  if [ "$MINE_SCOPED" -eq 0 ]; then
    echo "  clean: nothing of yours on the judged GPU(s)"
  else
    echo
    echo "  $MINE_SCOPED process(es) of yours remain on the judged GPU(s)."
    echo "  If those belong to another project, re-run with GPUS set to chartgen's"
    echo "  GPU only, e.g.  GPUS=2 ./tasks.sh stop"
    PROBLEM=1
  fi
  [ "$MINE_OTHER" -gt 0 ] && echo "  $MINE_OTHER process(es) of yours on other GPUs were left running"
else
  echo "  nvidia-smi not available"
fi

echo
echo "runs recorded: $(( $(wc -l < artifacts/runs/index.csv 2>/dev/null || echo 1) - 1 ))"
echo "done. Re-launching will resume from the registry."
exit "$PROBLEM"

#!/usr/bin/env bash
# Run several sweeps back to back in one tmux window, in priority order.
#
#   GPUS=2 ./run_batch.sh                        # the default overnight batch
#   GPUS=2 ./run_batch.sh configs/sweeps/headline_v4.yaml   # a subset, in order
#
# WHY THIS EXISTS. launch_night.sh runs ONE config and refuses to start over an
# existing tmux session, which is correct for a single sweep and useless for a
# batch. Four separate launches would mean four sessions or four manual waits,
# and the point of an overnight window is that nobody is watching.
#
# PRIORITY ORDER IS THE WHOLE DESIGN. The deadline truncates whatever is still
# running at the morning cutoff, so the list is ordered most-decisive-first.
# If only the first sweep finishes, the night still answered the main question;
# if the batch is reordered so the expensive exploratory grid runs first, a
# deadline eats the result that mattered. Keep the cheap decisive work early.
#
# Each sweep is resumable from the registry, so a truncated batch picks up where
# it stopped on the next run rather than starting over.
set -uo pipefail

GPUS="${GPUS:?set GPUS, e.g. GPUS=2}"
SESSION="${SESSION:-chartgen}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Most decisive first. Costs measured at 495 ms per config-seed, per_class=600.
DEFAULT_CONFIGS=(
  configs/sweeps/headline_v4.yaml     #  24 cfg x 100 seeds, ~20 min + 6 banks
  configs/sweeps/depth_decoder.yaml   #  60 cfg x 100 seeds, ~50 min, banks shared
  configs/sweeps/depth_encoder.yaml   #  28 cfg x 100 seeds, ~23 min, banks shared
  configs/sweeps/model_scale.yaml     #  12 cfg x 100 seeds, ~10 min + 4 new banks
)

if [ "$#" -gt 0 ]; then
  CONFIGS=("$@")
else
  CONFIGS=("${DEFAULT_CONFIGS[@]}")
fi

# One GPU. Sharding a batch across GPUs would need the shard index to vary per
# config, and on a shared node the usual case is one claimed GPU anyway.
case "$GPUS" in
  *,*) echo "run_batch.sh takes a single GPU; got '$GPUS'." >&2
       echo "For multi-GPU sharding of one sweep, use launch_night.sh." >&2
       exit 1 ;;
esac
GPU="$GPUS"

command -v tmux >/dev/null 2>&1 || { echo "tmux not found" >&2; exit 1; }

# Validate every config BEFORE claiming a GPU or starting a session. Finding a
# typo in the fourth config after an hour of GPU time is avoidable.
MISSING=0
for c in "${CONFIGS[@]}"; do
  if [ ! -f "$c" ]; then echo "no such config: $c" >&2; MISSING=1; fi
done
[ "$MISSING" -eq 0 ] || exit 1

echo "validating configs ..."
if ! python - "${CONFIGS[@]}" <<'PYEOF'
import itertools
import sys

import yaml

total = 0
rows = []
for path in sys.argv[1:]:
    with open(path) as fh:
        spec = yaml.safe_load(fh)
    for key in ("experiment", "seeds", "axes", "fixed"):
        if key not in spec:
            print(f"  {path}: missing top-level key {key!r}")
            raise SystemExit(1)
    axes = spec["axes"]
    n = len(list(itertools.product(*(axes[k] for k in axes))))
    runs = n * len(spec["seeds"])
    total += runs
    rows.append((spec["experiment"], path, n, len(spec["seeds"]), runs))

names = [r[0] for r in rows]
if len(set(names)) != len(names):
    print(f"  two configs share an experiment name: {names}")
    print("  their records would land in one experiment and compare.py would")
    print("  refuse to tabulate it.")
    raise SystemExit(1)

print(f"  {'experiment':<20}{'cfg':>5}{'seeds':>7}{'runs':>8}{'est min':>9}")
for name, path, n, seeds, runs in rows:
    print(f"  {name:<20}{n:>5}{seeds:>7}{runs:>8}{runs * 0.495 / 60:>9.0f}")
print(f"  {'TOTAL':<20}{'':>5}{'':>7}{total:>8}{total * 0.495 / 60:>9.0f}")
PYEOF
then
  echo "config validation failed; nothing launched." >&2
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo
  echo "tmux session '$SESSION' already exists. Attach or stop it first:"
  echo "    tmux attach -t $SESSION"
  echo "    GPUS=$GPU ./tasks.sh stop"
  exit 1
fi

echo
echo "running preflight for GPU $GPU ..."
if ! GPUS="$GPU" bash scripts/node/preflight.sh; then
  echo
  echo "preflight failed; nothing launched." >&2
  exit 1
fi

# Resolve the cutoff ONCE here and pass it down, so every sweep in the batch
# shares one deadline rather than each computing its own as it starts. A batch
# whose last sweep begins at 07:50 must inherit the 08:00 stop, not get a fresh
# window.
STOP_AT="$(python - <<'PYEOF'
from chartgen.experiment.deadline import Deadline
print(Deadline.from_policy().stop_at.isoformat())
PYEOF
)"

STAMP="$(date '+%Y%m%dT%H%M%S')"
mkdir -p artifacts/logs
LIST="artifacts/logs/batch-${STAMP}.list"
printf '%s\n' "${CONFIGS[@]}" > "$LIST"

echo
echo "batch deadline: $STOP_AT"
echo "config list:    $LIST"
echo "launching ${#CONFIGS[@]} sweep(s) sequentially on GPU $GPU"

# The driver is written to a file rather than crammed into send-keys: quoting a
# loop through tmux is how a batch silently runs the wrong thing.
DRIVER="artifacts/logs/batch-${STAMP}.sh"
cat > "$DRIVER" <<DRIVEREOF
#!/usr/bin/env bash
set -uo pipefail
cd '$REPO_ROOT'
export CHARTGEN_STOP_AT='$STOP_AT'
BATCH_LOG='artifacts/logs/batch-${STAMP}.log'

echo "============================================================" | tee -a "\$BATCH_LOG"
echo "chartgen batch  gpu $GPU  started \$(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "\$BATCH_LOG"
echo "deadline \$CHARTGEN_STOP_AT" | tee -a "\$BATCH_LOG"
echo "============================================================" | tee -a "\$BATCH_LOG"

DONE=0; SKIPPED=0; FAILED=0
while read -r CFG; do
  [ -z "\$CFG" ] && continue

  # Check the deadline between sweeps. Without this, a batch past its cutoff
  # still pays Python startup and model loading for every remaining config
  # before each one independently decides to stop.
  if python -c "
import datetime, sys, zoneinfo
t = datetime.datetime.fromisoformat('\$CHARTGEN_STOP_AT')
if t.tzinfo is None: t = t.replace(tzinfo=zoneinfo.ZoneInfo('America/Los_Angeles'))
sys.exit(0 if datetime.datetime.now(t.tzinfo) >= t else 1)
" 2>/dev/null; then
    echo "[\$(date '+%H:%M:%S')] past deadline; skipping \$CFG" | tee -a "\$BATCH_LOG"
    SKIPPED=\$((SKIPPED+1))
    continue
  fi

  echo "" | tee -a "\$BATCH_LOG"
  echo "[\$(date '+%H:%M:%S')] >>> \$CFG" | tee -a "\$BATCH_LOG"
  # shard 0 of 1: this batch owns one GPU and runs whole sweeps, not shards.
  bash scripts/node/run_shard.sh $GPU 0 1 "\$CFG"
  STATUS=\$?
  if [ "\$STATUS" -eq 0 ]; then
    DONE=\$((DONE+1))
    echo "[\$(date '+%H:%M:%S')] <<< \$CFG ok" | tee -a "\$BATCH_LOG"
  else
    FAILED=\$((FAILED+1))
    # Continue rather than abort: one bad config should not cost the night's
    # remaining work, and every sweep is independently resumable.
    echo "[\$(date '+%H:%M:%S')] <<< \$CFG FAILED (status \$STATUS), continuing" \
      | tee -a "\$BATCH_LOG"
  fi
done < '$LIST'

echo "" | tee -a "\$BATCH_LOG"
echo "============================================================" | tee -a "\$BATCH_LOG"
echo "BATCH COMPLETE  ok=\$DONE failed=\$FAILED skipped=\$SKIPPED" | tee -a "\$BATCH_LOG"
echo "records now in registry: \$(( \$(wc -l < artifacts/runs/index.csv 2>/dev/null || echo 1) - 1 ))" | tee -a "\$BATCH_LOG"
echo "finished \$(date '+%Y-%m-%d %H:%M:%S %Z')" | tee -a "\$BATCH_LOG"
echo "============================================================" | tee -a "\$BATCH_LOG"
DRIVEREOF
chmod +x "$DRIVER"

tmux new-session -d -s "$SESSION" -n "batch"
tmux send-keys -t "$SESSION:batch" "bash '$DRIVER'" C-m

# Monitor window, scoped to the claimed GPU so another user's full card is not
# alarming at a glance.
tmux new-window -t "$SESSION" -n "watch"
tmux send-keys -t "$SESSION:watch" \
  "cd '$REPO_ROOT' && watch -n 60 'nvidia-smi -i $GPU --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader; echo; echo \"records: \$(( \$(wc -l < artifacts/runs/index.csv 2>/dev/null || echo 1) - 1 ))\"; echo; tail -n 6 artifacts/logs/batch-${STAMP}.log'" C-m

echo
echo "launched. Useful commands:"
echo "    tmux attach -t $SESSION            (ctrl-b then d to DETACH)"
echo "    tail -f artifacts/logs/batch-${STAMP}.log"
echo "    GPUS=$GPU ./tasks.sh stop          stop everything cleanly"

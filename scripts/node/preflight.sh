#!/usr/bin/env bash
# Preflight for the shared GPU node. Run this BEFORE launching any batch.
#
#   ./preflight.sh                 # checks every GPU, claims none
#   GPUS=2 ./preflight.sh          # claims GPU 2 only
#   GPUS=0,1,2,3 ./preflight.sh    # claims all four
#
# "Claiming" a GPU means this run intends to use it. The rule is never to
# obstruct another user, which means: do not take a GPU someone else is on. It
# does NOT mean refusing to run whenever anyone else is active. So another
# user's process on a GPU you are NOT claiming is reported as context, and only
# a collision on a GPU you ARE claiming is a failure.
#
# Exits non-zero if launching would be a bad idea, so a launcher can gate on it:
#   GPUS=2 ./preflight.sh && GPUS=2 ./launch_night.sh <config>
set -uo pipefail

FAIL=0
WARN=0
HOME_MIN_GB="${HOME_MIN_GB:-10}"
ME="$(whoami)"

hr() { printf '%s\n' "------------------------------------------------------------"; }
ok()   { printf '  [ ok ] %s\n' "$1"; }
warn() { printf '  [warn] %s\n' "$1"; WARN=$((WARN+1)); }
bad()  { printf '  [FAIL] %s\n' "$1"; FAIL=$((FAIL+1)); }

hr; echo "chartgen preflight -- $(date '+%Y-%m-%d %H:%M:%S %Z') on $(hostname)"
echo "claiming GPUs: ${GPUS:-<none; inspection only>}"; hr

# ---------------------------------------------------------------- 1. GPUs
echo "GPUs"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  bad "nvidia-smi not found; this does not look like the GPU node"
else
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
             --format=csv,noheader | sed 's/^/        /'

  # Map each running compute process to a GPU index. nvidia-smi reports
  # gpu_uuid on compute-apps, not index, so the uuid->index table is built
  # first. Without this mapping there is no way to tell whose process is on
  # which GPU, and the whole claimed/unclaimed distinction collapses.
  declare -A UUID2IDX=()
  while IFS=, read -r idx uuid; do
    idx="$(echo "$idx" | tr -d ' ')"; uuid="$(echo "$uuid" | tr -d ' ')"
    [ -n "$uuid" ] && UUID2IDX["$uuid"]="$idx"
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null)

  CLAIMED=",${GPUS:-},"
  BUSY_CLAIMED=0; BUSY_OTHER=0; MINE_ANY=0
  echo
  echo "        compute processes:"
  FOUND_ANY=0
  MPS_SEEN=""
  while IFS=, read -r uuid pid mem pname; do
    uuid="$(echo "$uuid" | tr -d ' ')"; pid="$(echo "$pid" | tr -d ' ')"
    mem="$(echo "$mem" | sed 's/^ *//')"; pname="$(echo "$pname" | sed 's/^ *//')"
    [ -z "$pid" ] && continue
    FOUND_ANY=1
    gpu="${UUID2IDX[$uuid]:-?}"
    owner="$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')"
    [ -z "$owner" ] && owner="(exited)"
    short="$(basename "${pname:-?}")"

    # Infrastructure, not a competing job. The CUDA MPS server is started once
    # per node and attaches to EVERY GPU with a small allocation (~62MiB). It
    # is usually owned by whoever set it up, so a naive "another user's process
    # is on my GPU" check fails on every GPU forever and the launcher can never
    # run. It is reported separately and loudly instead, because an MPS daemon
    # is also the most likely cause of torch failing to initialise on a node
    # where it otherwise looks healthy.
    is_infra=0
    case "$short" in
      nvidia-cuda-mps-server|nvidia-cuda-mps-control|nvidia-persistenced) is_infra=1 ;;
    esac

    tag=""
    case "$CLAIMED" in *",$gpu,"*) tag=" <- claimed by this run" ;; esac
    [ "$is_infra" -eq 1 ] && tag="$tag  [infrastructure]"
    printf '          gpu %-2s pid %-8s %-10s %-11s %-26s%s\n' \
           "$gpu" "$pid" "$owner" "$mem" "$short" "$tag"

    if [ "$is_infra" -eq 1 ]; then
      case "$MPS_SEEN" in
        *"$short"*) : ;;
        *) MPS_SEEN="${MPS_SEEN}${short} (owner $owner); " ;;
      esac
      continue
    fi
    if [ "$owner" = "$ME" ]; then
      MINE_ANY=$((MINE_ANY+1))
      # Your own job on a GPU you are claiming is the realistic mistake:
      # launching chartgen onto the GPU already running your research work.
      # Allowed, but it will contend for memory, so name the GPU.
      case "$CLAIMED" in *",$gpu,"*) MINE_CLAIMED="${MINE_CLAIMED:-} $gpu" ;; esac
    else
      case "$CLAIMED" in
        *",$gpu,"*) BUSY_CLAIMED=$((BUSY_CLAIMED+1)); BUSY_WHO="${BUSY_WHO:-}$owner/$short " ;;
        *)          BUSY_OTHER=$((BUSY_OTHER+1)) ;;
      esac
    fi
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader 2>/dev/null)
  [ "$FOUND_ANY" -eq 0 ] && echo "          (none)"

  echo
  if [ -n "${GPUS:-}" ]; then
    if [ "$BUSY_CLAIMED" -gt 0 ]; then
      bad "$BUSY_CLAIMED job(s) from other users on GPU(s) you are claiming (${GPUS}): ${BUSY_WHO:-}. Pick a different GPU or wait."
    else
      ok "no other users' jobs on the GPU(s) you are claiming (${GPUS})"
    fi
  fi
  if [ -n "${MPS_SEEN:-}" ]; then
    # Not a failure, but worth seeing every time: if the torch allocation check
    # below fails on a node that otherwise looks fine, this daemon is the first
    # suspect, and knowing it is present turns a confusing error into a known one.
    warn "CUDA MPS present: ${MPS_SEEN%; }. Harmless while compute mode is Default. If the torch check below fails to allocate, this is the first thing to blame."
  fi
  [ "$BUSY_OTHER" -gt 0 ] && \
    ok "$BUSY_OTHER process(es) from other users are on GPUs you are NOT claiming; leaving them alone"
  if [ -n "${MINE_CLAIMED:-}" ]; then
    warn "you already have a process on GPU(s)${MINE_CLAIMED}, which this run is also claiming. If that is your research job, claim a different GPU."
  elif [ "$MINE_ANY" -gt 0 ]; then
    ok "$MINE_ANY process(es) of yours are on other GPUs (another project); not touching them"
  fi

  # Free memory on the claimed GPUs. A GPU with an idle process still holding
  # 70GB is not usable, and "no other user is running" is not the same as
  # "there is memory to run in".
  if [ -n "${GPUS:-}" ]; then
    for g in ${GPUS//,/ }; do
      read -r used total _rest < <(nvidia-smi -i "$g" \
        --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ',')
      # Validate before arithmetic: a non-numeric field here would be a bash
      # syntax error mid-preflight, which is a confusing way to learn that
      # nvidia-smi returned something unexpected.
      case "${used:-}${total:-}" in
        ""|*[!0-9]*)
          bad "GPU $g: could not read memory from nvidia-smi (got '${used:-} ${total:-}'); is that index valid?"
          continue ;;
      esac
      free=$((total - used))
      if [ "$free" -lt 8000 ]; then
        bad "GPU $g has only ${free}MiB free of ${total}MiB; not enough to load a model"
      else
        ok "GPU $g has ${free}MiB free of ${total}MiB"
      fi
    done
  fi
fi

# ------------------------------------------------- 2. torch sees the GPUs
echo
echo "torch"
PY="${PY:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then
  bad "$PY not on PATH (activate the venv first: source .venv/bin/activate)"
else
  # Scope the check to the claimed GPUs, so a blocked GPU 0 does not make this
  # look broken. With CUDA_VISIBLE_DEVICES set, device 0 IS the claimed GPU.
  TORCH_OUT=$(CUDA_VISIBLE_DEVICES="${GPUS:-${CUDA_VISIBLE_DEVICES:-}}" "$PY" - <<'PYEOF' 2>&1
import os
try:
    import torch
except Exception as exc:
    print(f"IMPORT_FAIL {type(exc).__name__}: {exc}")
else:
    print(f"VERSION {torch.__version__}")
    print(f"VISIBLE {os.environ.get('CUDA_VISIBLE_DEVICES', '<all>')}")
    try:
        available = torch.cuda.is_available()
    except Exception as exc:
        print(f"CUDA_ERROR {type(exc).__name__}: {exc}")
    else:
        print(f"CUDA {available}")
        if available:
            print(f"COUNT {torch.cuda.device_count()}")
            print(f"NAME {torch.cuda.get_device_name(0)}")
            # Actually allocate. is_available() has returned True on this node
            # while a stale daemon still prevented a real allocation, so the
            # flag alone is not evidence.
            try:
                x = torch.zeros(2048, 2048, device="cuda")
                print(f"ALLOC ok {(x + 1).sum().item():.0f}")
                free, total = torch.cuda.mem_get_info()
                print(f"MEMINFO {free // 2**20}MiB free of {total // 2**20}MiB")
            except Exception as exc:
                print(f"ALLOC_FAIL {type(exc).__name__}: {exc}")
PYEOF
)
  echo "$TORCH_OUT" | sed 's/^/        /'
  case "$TORCH_OUT" in
    *IMPORT_FAIL*) bad "torch will not import" ;;
    *ALLOC_FAIL*)  bad "torch sees CUDA but cannot allocate. This is the stale-daemon symptom. Find the holder: nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv" ;;
    *"CUDA False"*) bad "torch cannot see CUDA" ;;
    *"ALLOC ok"*)  ok "torch allocated on the claimed GPU" ;;
    *)             warn "could not interpret the torch check" ;;
  esac
fi

# ------------------------------------------------------------- 3. disk
echo
echo "disk"
HOME_AVAIL_GB=$(df -BG --output=avail "$HOME" 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -z "${HOME_AVAIL_GB:-}" ]; then
  warn "could not read free space for $HOME"
else
  df -h "$HOME" | sed 's/^/        /'
  if [ "$HOME_AVAIL_GB" -lt "$HOME_MIN_GB" ]; then
    bad "only ${HOME_AVAIL_GB}G free in \$HOME (need ${HOME_MIN_GB}G). A run that fills the disk loses its artifacts too."
  else
    ok "${HOME_AVAIL_GB}G free in \$HOME"
  fi
fi
if [ -d artifacts ]; then
  echo "        artifacts/: $(du -sh artifacts 2>/dev/null | cut -f1)"
  CACHE_MB=$(du -sm artifacts/cache 2>/dev/null | cut -f1 || echo 0)
  [ "${CACHE_MB:-0}" -gt 5000 ] && warn "feature cache is ${CACHE_MB}MB; './tasks.sh clean-cache' if space is tight"
fi
# Model weights land here and are easy to forget about.
if [ -d "$HOME/.cache/huggingface" ]; then
  echo "        HF cache:   $(du -sh "$HOME/.cache/huggingface" 2>/dev/null | cut -f1)"
fi

# ----------------------------------------------------------- 4. deadline
echo
echo "deadline"
"$PY" - <<'PYEOF' 2>/dev/null | sed 's/^/        /' || warn "could not compute the deadline"
from chartgen.experiment.deadline import Deadline
d = Deadline.from_env()
print(d.describe() if d else "no deadline (CHARTGEN_NO_DEADLINE is set)")
PYEOF

# --------------------------------------------------------------- 5. env
echo
echo "environment"
[ -n "${VIRTUAL_ENV:-}" ] && ok "venv active: $VIRTUAL_ENV" || warn "no venv active"
[ -f .env ] && ok ".env present" || warn "no .env (cp .env.example .env)"
echo "        CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "        tmux sessions: $(tmux ls 2>/dev/null | wc -l)"

hr
if [ "$FAIL" -gt 0 ]; then
  echo "PREFLIGHT FAILED: $FAIL problem(s), $WARN warning(s). Do not launch."
  exit 1
fi
echo "PREFLIGHT OK: 0 problems, $WARN warning(s). Safe to launch."
exit 0

#!/usr/bin/env bash
# Task runner. Same targets as the Makefile.
#
#   ./tasks.sh help
#   ./tasks.sh setup
#   ./tasks.sh dataset-health
#
# This exists because C:\chartgen\Makefile cannot be written by the tool that
# created this project (Windows protects that filename). The Makefile is here as
# Makefile.txt; `mv Makefile.txt Makefile` in WSL and `make` works identically.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${PY:-python3}"
CONFIG="${CONFIG:-configs/sweeps/layer_sweep.yaml}"
Q="${Q:-Plot Microsoft total assets from 2020 to 2024}"

case "${1:-help}" in
# ---------------------------------------------------------------- setup
setup-uv)     uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]' && \
              echo && echo "core installed via uv. source .venv/bin/activate" ;;
setup)        $PY -m venv .venv && .venv/bin/pip install --upgrade pip && \
              .venv/bin/pip install -e '.[dev]' && \
              echo && echo "core installed. dataset-health, gate and router-hashed work now." ;;
setup-models) .venv/bin/pip install -e '.[models,finetune,db,serve]' ;;
setup-node)   echo "CUDA 12.8 wheel (H100/Blackwell)."
              .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128 && \
              .venv/bin/pip install -e '.[models,finetune,db,serve,dev]' && \
              .venv/bin/python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())" ;;
env)          [ -f .env ] && echo ".env exists; not overwriting" || \
              { cp .env.example .env; echo "wrote .env -- set CHARTGEN_SEC_USER_AGENT"; } ;;
test)         $PY -m pytest -q 2>/dev/null || $PY tests/_minirunner.py ;;
lint)         $PY -m ruff check src tests ;;
# ------------------------------------------------------------- database
db-up)        docker compose up -d
              for i in $(seq 1 30); do
                docker compose exec -T postgres pg_isready -U chartgen -d chartgen >/dev/null 2>&1 && break
                sleep 1; done
              docker compose exec -T postgres pg_isready -U chartgen -d chartgen ;;
db-down)      docker compose down ;;
db-migrate)   $PY -m chartgen.cli db-migrate ;;
db-migrate-novector) $PY -m chartgen.cli db-migrate --no-vector ;;
db-health)    $PY -m chartgen.cli db-health ;;
db-shell)     docker compose exec postgres psql -U chartgen -d chartgen ;;
# ----------------------------------------------------------------- data
dataset)        $PY -m chartgen.cli dataset-build ;;
dataset-health) $PY -m chartgen.cli dataset-health ;;
ingest)         $PY -m chartgen.cli ingest --years 5 ;;
ingest-small)   $PY -m chartgen.cli ingest --tickers AAPL,MSFT,NVDA --years 2 --skip-embeddings ;;
# --------------------------------------------------------------- router
gate)           $PY -m chartgen.cli gate --arm "${ARM:-hashed}" ;;
router-hashed)  $PY -m chartgen.cli router-run --arm hashed --seeds 5 ;;
router-decoder) $PY -m chartgen.cli router-run --arm decoder --layer "${LAYER:-14}" --seeds 5 ;;
router-encoder) $PY -m chartgen.cli router-run --arm encoder --seeds 5 ;;
sweep-layer)     $PY -m chartgen.cli sweep configs/sweeps/layer_sweep.yaml ;;
sweep-trainsize) $PY -m chartgen.cli sweep configs/sweeps/trainsize_sweep.yaml ;;
sweep-arms)      $PY -m chartgen.cli sweep configs/sweeps/arm_comparison.yaml ;;
# --------------------------------------------------------------- system
ablation)      $PY -m chartgen.cli ablation ;;
ask)           $PY -m chartgen.cli ask "$Q" ;;
serve)         $PY -m chartgen.cli serve ;;
serve-offline) $PY -m chartgen.cli serve --offline ;;
# ----------------------------------------------------------------- node
preflight)  bash scripts/node/preflight.sh ;;
launch)     bash scripts/node/launch_night.sh "$CONFIG" ;;
stop)       bash scripts/node/stop_all.sh ;;
status)     echo "last 12 runs:"
            tail -n 12 artifacts/runs/index.csv 2>/dev/null | column -t -s, || echo "  (none yet)" ;;
# ---------------------------------------------------------------- clean
clean-cache) rm -rf artifacts/cache && echo "feature cache cleared" ;;
clean-runs)  read -rp "delete ALL run records? [y/N] " a
             [ "$a" = "y" ] && rm -rf artifacts/runs && echo deleted || echo kept ;;
clean)       find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
             rm -rf .pytest_cache .ruff_cache build dist ./*.egg-info; echo cleaned ;;
help|*)
  echo "chartgen tasks   (env overrides: PY= CONFIG= Q= ARM= LAYER=)"
  echo
  echo "  setup setup-uv setup-models setup-node env test lint"
  echo "  db-up db-down db-migrate db-migrate-novector db-health db-shell"
  echo "  dataset dataset-health ingest ingest-small"
  echo "  gate router-hashed router-decoder router-encoder"
  echo "  sweep-layer sweep-trainsize sweep-arms"
  echo "  ablation ask serve serve-offline"
  echo "  preflight launch stop status"
  echo "  clean clean-cache clean-runs"
  echo
  echo "start here:  ./tasks.sh setup && source .venv/bin/activate && ./tasks.sh test"
  ;;
esac

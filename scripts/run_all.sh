#!/usr/bin/env bash
# All FedBank runs of one stream: every label budget, three seeds, then the summary table.
#   bash scripts/run_all.sh                         # IAMATA-25, budgets 2 5 10 20 50 100 (the paper's main results)
#   BUDGETS="2 5 10" bash scripts/run_all.sh configs/iamata25b.yaml   # IAMATA-25-B, the second joining order
# Arguments: [stream config (configs/iamata25.yaml)] [data root (data)] [runs directory (runs)] [device (cuda:0)]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/iamata25.yaml}"; DATA="${2:-data}"; RUNS="${3:-runs}"; DEVICE="${4:-cuda:0}"
BUDGETS="${BUDGETS:-2 5 10 20 50 100}"; SEEDS="${SEEDS:-1 2 3}"
NAME="$(basename "$CONFIG" .yaml)"
for BUDGET in $BUDGETS; do
  for SEED in $SEEDS; do
    python train.py --config "$CONFIG" --budget "$BUDGET" --seed "$SEED" --data-root "$DATA" \
      --output "$RUNS/${NAME}_b${BUDGET}_seed${SEED}" --device "$DEVICE"
  done
done
python scripts/summarise.py "$RUNS"/"${NAME}"_b*_seed*

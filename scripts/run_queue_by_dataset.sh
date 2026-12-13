#!/usr/bin/env bash
# Same as run_queue.sh but dataset-major: all variants on small/medium datasets first,
# so a complete comparison is available early. Resumable (skips finished folds).
# Override the lists with env vars, e.g.
#   DATASETS="NCI1 NCI109" ABL_DATASETS="NCI1" bash scripts/run_queue_by_dataset.sh configs/paper.yaml
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=${1:-configs/paper_2cpu.yaml}
LOG=work/progress.log
mkdir -p work
DATASETS=${DATASETS:-"MUTAG PTC_MR BZR COX2 ENZYMES IMDB-BINARY IMDB-MULTI PROTEINS DD NCI1 NCI109 Mutagenicity REDDIT-BINARY"}
MAIN="bs_tau wl ldp netlsd deg_hist tau bs wl_labels wl_bs_tau"
ABL_DATASETS=${ABL_DATASETS:-"PROTEINS IMDB-BINARY NCI1"}
ABL="bs_r1 bs_real bs_rank bs_deg bs_spec"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
for ds in $DATASETS; do
  for v in $MAIN; do
    python3 -m bsgraph evaluate --config "$CFG" --dataset "$ds" --variant "$v" 2>&1 | grep -E "acc |Traceback|Error" | tee -a "$LOG" || true
  done
  log "DATASET DONE $ds"
done
for ds in $ABL_DATASETS; do
  for v in $ABL; do
    python3 -m bsgraph evaluate --config "$CFG" --dataset "$ds" --variant "$v" 2>&1 | grep -E "acc |Traceback|Error" | tee -a "$LOG" || true
  done
done
python3 -m bsgraph tables --config "$CFG" 2>&1 | tee -a "$LOG"
log "QUEUE DONE"

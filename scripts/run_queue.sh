#!/usr/bin/env bash
# Resumable driver: features -> sanity -> main variants -> ablations -> tables.
# Every step skips work already on disk, so the script can be relaunched after an interruption.
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=${1:-configs/paper_2cpu.yaml}
LOG=work/progress.log
mkdir -p work
DATASETS="MUTAG PTC_MR BZR COX2 ENZYMES IMDB-BINARY IMDB-MULTI PROTEINS DD NCI1 NCI109 Mutagenicity REDDIT-BINARY"
MAIN="bs_tau bs tau wl wl_bs_tau wl_labels deg_hist ldp netlsd"
ABL_DATASETS="PROTEINS IMDB-BINARY NCI1"
ABL="bs_r1 bs_real bs_rank bs_deg bs_spec"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

for ds in $DATASETS; do
  python3 -m bsgraph features --config "$CFG" --dataset "$ds" 2>&1 | grep -v -i warn | tee -a "$LOG" || log "FEATURES FAILED $ds"
done
for ds in $DATASETS; do
  if [ ! -f "work/sanity/$ds.json" ]; then
    python3 -m bsgraph sanity --config "$CFG" --dataset "$ds" 2>&1 | grep -v -i warn | tee -a "$LOG" || log "SANITY FAILED $ds"
  fi
done
for v in $MAIN; do
  for ds in $DATASETS; do
    python3 -m bsgraph evaluate --config "$CFG" --dataset "$ds" --variant "$v" 2>&1 | grep -E "acc |Traceback|Error" | tee -a "$LOG" || true
  done
done
for ds in $ABL_DATASETS; do
  for v in $ABL; do
    python3 -m bsgraph evaluate --config "$CFG" --dataset "$ds" --variant "$v" 2>&1 | grep -E "acc |Traceback|Error" | tee -a "$LOG" || true
  done
done
python3 -m bsgraph tables --config "$CFG" 2>&1 | tee -a "$LOG"
log "QUEUE DONE"

#!/usr/bin/env bash
# run_pipeline.sh — Run the example study end-to-end (glym preprocess + analysis + merge).
#
# Usage:
#   bash run_pipeline.sh [--config config.example-study.json] [--cohorts "a b c"] \
#                        [--idio-only] [--analyze-only] [--workers N] [--dry-run]
#
# Stages:
#   1-2. Preprocessing (iDIO + FreeSurfer) via `glym preprocess`
#   3.   FWE + ALPS + PVS + regional stats via analyze_study.py
#   4.   Merge per-cohort Excel into one workbook

set -o pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$STUDY_DIR/config.example-study.json"
COHORTS=(example-study)
IDIO_ONLY=0
ANALYZE_ONLY=0
WORKERS=4
DRY_RUN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)       CONFIG="$2"; shift 2 ;;
    --cohorts)      read -r -a COHORTS <<< "$2"; shift 2 ;;
    --idio-only)    IDIO_ONLY=1; shift ;;
    --analyze-only) ANALYZE_ONLY=1; shift ;;
    --workers)      WORKERS="$2"; shift 2 ;;
    --dry-run)      DRY_RUN="--dry-run"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

command -v glym >/dev/null 2>&1 || { echo "ERROR: 'glym' not found on PATH. Install it (pip install -e .) and run 'glym setup'." >&2; exit 1; }

BIDS_ROOT="$(python3 -c "import json; d=json.load(open('$CONFIG')); print(d.get('study',{}).get('bids_root',''))")"
LOG_DIR="${BIDS_ROOT:+$(dirname "$BIDS_ROOT")/logs}"; LOG_DIR="${LOG_DIR:-$STUDY_DIR/logs}"
mkdir -p "$LOG_DIR"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$LOG_DIR/pipeline_${TS}.log"
exec > >(tee -a "$LOG") 2>&1

echo "=== example study pipeline run: $TS ==="
echo "Cohorts: ${COHORTS[*]}"
echo "Config : $CONFIG"
echo "Log    : $LOG"

for COHORT in "${COHORTS[@]}"; do
  CFG="$STUDY_DIR/config.${COHORT}.json"; [[ -f "$CFG" ]] || CFG="$CONFIG"
  echo ""
  echo "════════════════════════════════════════════"
  echo "  Cohort: $COHORT   (config: $CFG)"
  echo "════════════════════════════════════════════"

  if [[ $ANALYZE_ONLY -eq 0 ]]; then
    echo "[$(date +%H:%M:%S)] Stage 1-2: glym preprocess ($COHORT)"
    if [[ -n "$DRY_RUN" ]]; then
      echo "  (dry-run) glym preprocess -c $CFG"
    else
      glym preprocess -c "$CFG" || echo "WARNING: preprocessing returned non-zero for $COHORT"
    fi
  fi

  if [[ $IDIO_ONLY -eq 0 ]]; then
    echo "[$(date +%H:%M:%S)] Stage 3: analysis ($COHORT)"
    python3 "$STUDY_DIR/analyze_study.py" -c "$CFG" --workers "$WORKERS" $DRY_RUN \
      || echo "WARNING: analysis returned non-zero for $COHORT"
  fi
  echo "[$(date +%H:%M:%S)] Cohort $COHORT done"
done

if [[ $IDIO_ONLY -eq 0 && -z "$DRY_RUN" ]]; then
  echo "[$(date +%H:%M:%S)] Stage 4: Merging Excel summaries"
  python3 "$STUDY_DIR/merge_analyses.py" --bids-root "$BIDS_ROOT" --cohorts "${COHORTS[*]}"
fi

echo ""
echo "=== Pipeline complete: $(date) ==="

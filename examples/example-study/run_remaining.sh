#!/usr/bin/env bash
# run_remaining.sh — Resume the example study: preprocess -> analysis -> merge.
#
# Usage:
#   bash run_remaining.sh [--config config.example-study.json] [--cohorts "a b c"] \
#                         [--bids-root DIR] [--workers N] [--analyze-only] [--merge-only]

set -o pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$STUDY_DIR/config.example-study.json"
COHORTS=(example-study)
BIDS_ROOT=""
WORKERS=4
ANALYZE_ONLY=0
MERGE_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)       CONFIG="$2"; shift 2 ;;
    --cohorts)      read -r -a COHORTS <<< "$2"; shift 2 ;;
    --bids-root)    BIDS_ROOT="$2"; shift 2 ;;
    --workers)      WORKERS="$2"; shift 2 ;;
    --analyze-only) ANALYZE_ONLY=1; shift ;;
    --merge-only)   MERGE_ONLY=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

command -v glym >/dev/null 2>&1 || { echo "ERROR: 'glym' not found on PATH. Install it (pip install -e .) and run 'glym setup'." >&2; exit 1; }

if [[ -z "$BIDS_ROOT" ]]; then
  BIDS_ROOT="$(python3 -c "import json; d=json.load(open('$CONFIG')); print(d.get('study',{}).get('bids_root',''))")"
fi
if [[ -z "$BIDS_ROOT" ]]; then
  echo "ERROR: could not determine BIDS root; pass --bids-root." >&2; exit 1
fi

LOG_DIR="$(dirname "$BIDS_ROOT")/logs"
mkdir -p "$LOG_DIR"
TS=$(date +%Y%m%d_%H%M%S)
MASTER_LOG="$LOG_DIR/remaining_${TS}.log"

# ─── helpers ────────────────────────────────────────────────────────────────
count_sessions()     { find "$BIDS_ROOT/$1" -mindepth 2 -maxdepth 2 -name "ses-*" -type d 2>/dev/null | wc -l; }
count_idio_done()    { find "$BIDS_ROOT/$1/derivatives/glym" -name "5_DTIFIT" -type d 2>/dev/null | wc -l; }
count_fs_done()      { find "$BIDS_ROOT/$1/derivatives/glym" -name "recon-all.done" 2>/dev/null | wc -l; }
count_analyses_done(){ find "$BIDS_ROOT/$1/derivatives/glym" -name "fwe" -type d 2>/dev/null | wc -l; }
is_running()         { kill -0 "$1" 2>/dev/null; }

print_progress() {
  local stage="$1"
  local ts; ts=$(date '+%Y-%m-%d %H:%M:%S')
  echo ""
  echo "============================================================"
  printf "  %-42s %s\n" "$stage" "$ts"
  echo "============================================================"
  printf "  %-16s %8s %11s %11s %10s\n" "Cohort" "Sessions" "iDIO done" "FS done" "Analysis"
  local total_ses=0 total_idio=0 total_fs=0 total_an=0
  for C in "${COHORTS[@]}"; do
    local ses idio fs an
    ses=$(count_sessions "$C"); idio=$(count_idio_done "$C"); fs=$(count_fs_done "$C"); an=$(count_analyses_done "$C")
    printf "  %-16s %8s %11s %11s %10s\n" "$C" "$ses" "$idio/$ses" "$fs/$ses" "$an/$ses"
    total_ses=$((total_ses+ses)); total_idio=$((total_idio+idio)); total_fs=$((total_fs+fs)); total_an=$((total_an+an))
  done
  printf "  %-16s %8s %11s %11s %10s\n" "TOTAL" "$total_ses" "$total_idio/$total_ses" "$total_fs/$total_ses" "$total_an/$total_ses"
  local preproc_running; preproc_running=$(pgrep -fc "glym preprocess" 2>/dev/null || echo 0)
  local recon_running;   recon_running=$(pgrep -c "recon-all" 2>/dev/null || echo 0)
  local analyze_running; analyze_running=$(pgrep -fc "analyze_study" 2>/dev/null || echo 0)
  printf "  preprocess jobs   : %d running\n" "$preproc_running"
  printf "  recon-all jobs    : %d running\n" "$recon_running"
  printf "  analysis jobs     : %d running\n" "$analyze_running"
  echo "============================================================"
}

monitor_jobs() {
  local interval="$1"; shift
  local pids=("$@")
  while true; do
    local any_running=0
    for pid in "${pids[@]}"; do
      if is_running "$pid"; then any_running=1; break; fi
    done
    print_progress "$CURRENT_STAGE"
    if [[ $any_running -eq 0 ]]; then echo "  All background jobs finished."; break; fi
    sleep "$interval"
  done
}

# ─── Stage 1: Preprocessing (iDIO + FreeSurfer via glym) ─────────────────────
if [[ $ANALYZE_ONLY -eq 0 && $MERGE_ONLY -eq 0 ]]; then
  CURRENT_STAGE="STAGE 1/3 — glym preprocess (iDIO + FreeSurfer)"
  echo "Starting preprocessing for all cohorts in background... Log: $MASTER_LOG"
  FS_PIDS=()
  for C in "${COHORTS[@]}"; do
    CFG="$STUDY_DIR/config.${C}.json"; [[ -f "$CFG" ]] || CFG="$CONFIG"
    nohup glym preprocess -c "$CFG" >> "$MASTER_LOG" 2>&1 &
    FS_PIDS+=($!); echo "  Launched $C preprocess (PID $!)"
  done
  echo "Progress updates every 60 s. Ctrl+C stops the monitor but NOT the jobs."
  monitor_jobs 60 "${FS_PIDS[@]}"
  for pid in "${FS_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  print_progress "STAGE 1/3 — Preprocessing COMPLETE"
fi

# ─── Stage 2: Analysis ───────────────────────────────────────────────────────
if [[ $MERGE_ONLY -eq 0 ]]; then
  CURRENT_STAGE="STAGE 2/3 — FWE + ALPS + PVS analysis"
  AN_PIDS=()
  for C in "${COHORTS[@]}"; do
    CFG="$STUDY_DIR/config.${C}.json"; [[ -f "$CFG" ]] || CFG="$CONFIG"
    nohup python3 "$STUDY_DIR/analyze_study.py" -c "$CFG" --workers "$WORKERS" >> "$MASTER_LOG" 2>&1 &
    AN_PIDS+=($!); echo "  Launched $C analysis (PID $!)"
  done
  monitor_jobs 60 "${AN_PIDS[@]}"
  for pid in "${AN_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  print_progress "STAGE 2/3 — Analysis COMPLETE"
fi

# ─── Stage 3: Merge Excel ────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  STAGE 3/3 — Merging Excel files"
echo "============================================================"
python3 "$STUDY_DIR/merge_analyses.py" --bids-root "$BIDS_ROOT" --cohorts "${COHORTS[*]}" | tee -a "$MASTER_LOG"

echo ""
echo "  DONE — $(date '+%Y-%m-%d %H:%M:%S')   Log: $MASTER_LOG"

#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
OUT_DIR="run_logs/antmaze_large_multitask"
mkdir -p "$OUT_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$OUT_DIR/seed0_summary_${STAMP}.txt"
/root/miniconda3/envs/fql/bin/python scripts/aggregate_antmaze_results.py   'offline_o2o/exp/fql/ANTL_T*_*_1P5M' > "$OUT"
ln -sfn "$(basename "$OUT")" "$OUT_DIR/seed0_summary_latest.txt"
printf 'summary=%s
latest=%s
' "$OUT" "$OUT_DIR/seed0_summary_latest.txt"

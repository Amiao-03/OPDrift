#!/usr/bin/env bash
set -euo pipefail

INTERVAL_SECONDS="${1:-600}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/fql/bin/python}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p run_logs/o2o_curve_snapshots

while true; do
  date -u +"[%Y-%m-%dT%H:%M:%SZ] archiving cube O2O curves"
  "${PYTHON_BIN}" scripts/archive_o2o_curves.py
  sleep "${INTERVAL_SECONDS}"
done

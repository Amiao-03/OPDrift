#!/usr/bin/env bash
set -euo pipefail

INTERVAL_SECONDS="${1:-600}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/fql/bin/python}"
GROUP_DIR="${GROUP_DIR:-offline_o2o/exp/fql/OPDRIFT_DBP_CUBE_O2O_D300_Q1RAW_DELAY100K_MIXEDTEACHER}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p run_logs/o2o_seed_summaries

while true; do
  stamp="$(date -u +%Y%m%d_%H%M%S)"
  snapshot="run_logs/o2o_seed_summaries/fixed_mixedteacher_seed_summary_${stamp}.txt"
  latest="run_logs/o2o_seed_summaries/fixed_mixedteacher_seed_summary_latest.txt"
  tmp="${snapshot}.tmp"

  {
    date -u +"[%Y-%m-%dT%H:%M:%SZ] fixed mixedteacher seed summary"
    echo "group_dir=${GROUP_DIR}"
    echo
    echo "## offline_start"
    "${PYTHON_BIN}" scripts/summarize_cube_o2o_results.py \
      --latest-per-seed --aggregate --aggregate-metric offline_start \
      "${GROUP_DIR}"
    echo
    echo "## offline_formal"
    "${PYTHON_BIN}" scripts/summarize_cube_o2o_results.py \
      --latest-per-seed --aggregate --aggregate-metric offline_formal \
      "${GROUP_DIR}"
    echo
    echo "## online_final_2m"
    "${PYTHON_BIN}" scripts/summarize_cube_o2o_results.py \
      --latest-per-seed --aggregate --aggregate-metric online_final_2m \
      "${GROUP_DIR}"
    echo
    echo "## online_best"
    "${PYTHON_BIN}" scripts/summarize_cube_o2o_results.py \
      --latest-per-seed --aggregate --aggregate-metric online_best \
      "${GROUP_DIR}"
    echo
    echo "## online_last3"
    "${PYTHON_BIN}" scripts/summarize_cube_o2o_results.py \
      --latest-per-seed --aggregate --aggregate-metric online_last3 \
      "${GROUP_DIR}"
  } > "${tmp}"

  mv "${tmp}" "${snapshot}"
  cp "${snapshot}" "${latest}"
  echo "snapshot=${snapshot}"
  sleep "${INTERVAL_SECONDS}"
done

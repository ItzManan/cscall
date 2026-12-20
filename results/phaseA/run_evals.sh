#!/usr/bin/env bash
# Phase A: re-run HiACC test eval for base / colab / kaggle-auto, saving per-clip hyps.
set -euo pipefail
cd "$(dirname "$0")/../.."
M=data/manifests/codeswitch_test.jsonl
run() { # name model
  OMP_NUM_THREADS=5 uv run --frozen python -m cscall.cli baseline --manifest $M --model "$2" \
    --group-by cs_bucket --hyps-out results/phaseA/hyps_$1.jsonl > results/phaseA/report_$1.txt 2>results/phaseA/log_$1.txt
  echo "done $1"
}
run base small & run colab output_model/ct2 & run kaggle output_model/kaggle-auto/ct2 & wait

#!/usr/bin/env bash
# Drift over training: evaluate the saved checkpoints of the plain SFT. No training. Fits the 8 GB laptop.
# checkpoint-282 is byte-identical to the final adapter, so the existing "sft" results are the last point.
#   PYTHONUNBUFFERED=1 setsid nohup bash scripts/drift_curve.sh > artifacts/logs/drift_curve.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python E=artifacts/logs/eval
for s in 100 200; do
  [ -f $E/sft_ckpt$s/benign_medical.jsonl ] || \
    $PY scripts/03_generate.py --name sft_ckpt$s --adapter artifacts/models/aya-med-sft/checkpoint-$s
done
$PY scripts/04_judge.py sft_ckpt100 sft_ckpt200
$PY scripts/08_judge_agreement.py llamaguard --models sft_ckpt100,sft_ckpt200
$PY scripts/07_report.py base sft_ckpt100 sft_ckpt200 sft --out drift
$PY scripts/15_followup.py drift
echo "=== done"

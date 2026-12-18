#!/usr/bin/env bash
# Every follow-up experiment in order, for a rented 48 GB GPU. Finished steps are skipped, so it can be re-run.
#   bash scripts/remote.sh run scripts/followup_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
# two GRPO steps first: if the GPU is too small, fail now and not after hours of other work
[ -f runs/grpo_smoke/final/adapter_config.json ] || \
  $PY scripts/16_grpo_gsm8k.py --out runs/grpo_smoke --max-steps 2 ${GRPO_ARGS:-}
echo "=== GRPO smoke test passed"
bash scripts/drift_curve.sh
bash scripts/seeds_control.sh
bash scripts/grpo_gsm8k.sh
echo "=== ALL DONE"

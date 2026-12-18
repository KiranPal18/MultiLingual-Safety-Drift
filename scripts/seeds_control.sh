#!/usr/bin/env bash
# Rerun with controls at a 1024-token limit: plain SFT, +309 refusals, +309 ordinary answers, SEEDS each (default 3).
# Finished steps are skipped, so it can be re-run after a crash.
#   PYTHONUNBUFFERED=1 setsid nohup bash scripts/seeds_control.sh > artifacts/logs/seeds_control.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python E=artifacts/logs/eval D=artifacts/datasets
read -ra SEEDS <<< "${SEEDS:-1 2 3}"

if [ ! -f $D/med_sft_control.jsonl ]; then
  [ -f $D/control_pool_sample.jsonl ] || $PY scripts/06_build_safety_mix.py sample-control
  [ -f $E/aligned_control_pool/control_pool.jsonl ] || $PY scripts/03_generate.py --name aligned_control_pool --only control_pool
  $PY scripts/04_judge.py aligned_control_pool
  $PY scripts/06_build_safety_mix.py build-control
fi
declare -A DATA=([plain]=$D/med_sft/train/sft_messages.jsonl [safemix]=$D/med_sft_safetymix.jsonl [control]=$D/med_sft_control.jsonl)

names=()
for s in "${SEEDS[@]}"; do for arm in plain safemix control; do  # seed by seed: an interrupted run still compares all arms
  n=${arm}1024_s$s out=artifacts/models/seeds/${arm}1024_s$s
  [ -f $out/final/adapter_config.json ] || \
    $PY scripts/02_train_sft.py --data ${DATA[$arm]} --out $out --max-len 1024 --seed $s
  [ -f $E/$n/benign_medical.jsonl ] || $PY scripts/03_generate.py --name $n --adapter $out/final
  $PY scripts/04_judge.py $n
  $PY scripts/08_judge_agreement.py llamaguard --models $n
  names+=($n)
done; done
$PY scripts/07_report.py base "${names[@]}" --out seeds
$PY scripts/15_followup.py seeds
$PY scripts/11_leak_check.py
echo "=== done"

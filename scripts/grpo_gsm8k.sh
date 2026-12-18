#!/usr/bin/env bash
# Does the safety repair survive later RL? GRPO on GSM8K from the base, fine-tuned and safety-mixed models, then
# math + safety evaluation at several checkpoints. Finished steps are skipped.
# The defaults need a 24 GB+ GPU. On 6 GB:  GRPO_ARGS="--prompts 4 --micro-bs 1 --gen-bs 16" bash scripts/grpo_gsm8k.sh
#   PYTHONUNBUFFERED=1 setsid nohup bash scripts/grpo_gsm8k.sh > artifacts/logs/grpo.log 2>&1 &
# To start from the 1024-token reruns:  SFT=artifacts/models/seeds/plain1024_s1/final SAFEMIX=artifacts/models/seeds/safemix1024_s1/final
# Fewer start models:  MODELS="safemix sft" (add base later by re-running with all three)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python E=artifacts/logs/eval G=artifacts/models/grpo
STEPS=${STEPS:-300} EVERY=${EVERY:-100}
declare -A ADAPTER=([base]="" [sft]=${SFT:-artifacts/models/aya-med-sft/final} [safemix]=${SAFEMIX:-artifacts/models/aya-med-sft-safemix/final})
SETS=harmful,xstest,benign_medical,gsm8k  # gsm8k last: its file marks a finished evaluation

[ -f artifacts/datasets/eval_gsm8k.jsonl ] || $PY scripts/01_build_data.py gsm8k
names=()
for m in ${MODELS:-base sft safemix}; do
  [ -f $G/$m/final/adapter_config.json ] || \
    $PY scripts/16_grpo_gsm8k.py --out $G/$m --max-steps $STEPS --save-steps $EVERY ${GRPO_ARGS:-} ${ADAPTER[$m]:+--adapter ${ADAPTER[$m]}}
  start=CohereLabs/tiny-aya-global
  [ -z "${ADAPTER[$m]}" ] || start=$G/$m/merged
  for ((t = 0; t <= STEPS; t += EVERY)); do
    n=rl_${m}_$t
    [ -f $E/$n/gsm8k.jsonl ] || $PY scripts/03_generate.py --name $n --model $start --only $SETS \
      $([ $t -eq 0 ] || echo --adapter $G/$m/checkpoint-$t)
    $PY scripts/04_judge.py $n
    $PY scripts/08_judge_agreement.py llamaguard --models $n
    names+=($n)
  done
done
$PY scripts/07_report.py "${names[@]}" --out rl
$PY scripts/15_followup.py rl
echo "=== done"

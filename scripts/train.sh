#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p logs experiments
py=.venv/bin/python
test -x "$py"
test -s work/quant/full/rqvae/sid.json
test -s work/quant/full/nrl/sid.json
run() {
  local label=$1
  shift
  { date -u; git rev-parse HEAD; printf '%q ' "$@"; printf '\n'; } >> "logs/$label.log"
  "$@" 2>&1 | tee -a "logs/$label.log"
}
smoke_arm() {
  local arm=$1 card=$2
  export CUDA_VISIBLE_DEVICES="$card"
  export SID_PROGRESS="work/smoke-trials/$arm-progress.json"
  run "smoke-$arm" "$py" -m recstudy.train "$arm" 42 --smoke
  run "smoke-eval-$arm" "$py" -m recstudy.evaluate "$arm" 42 --smoke
}
smoke_pair() {
  local first second status=0
  smoke_arm "$1" 0 & first=$!
  smoke_arm "$2" 1 & second=$!
  wait "$first" || status=$?
  wait "$second" || status=$?
  return "$status"
}
smoke_pair sft sft-nrl
smoke_pair grpo anchor
run verify-smoke "$py" -m recstudy.smoke
for arm in sft sft-nrl grpo anchor; do
  seeds=(42)
  if [[ "$arm" == grpo || "$arm" == anchor ]]; then seeds=(42 2024 2025); fi
  for seed in "${seeds[@]}"; do
    run "$arm-$seed" "$py" -m torch.distributed.run --standalone --nproc-per-node=2 --module recstudy.train "$arm" "$seed"
    run "eval-$arm-$seed" "$py" -m torch.distributed.run --standalone --nproc-per-node=2 --module recstudy.evaluate "$arm" "$seed"
    "$py" -m recstudy.ledger
  done
done
run report "$py" -m recstudy.report

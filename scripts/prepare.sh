#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs work/setup
exec 7>work/setup/prepare.lock
flock 7
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
py=.venv/bin/python
run() {
    local name=$1
    shift
    { date -u; git rev-parse HEAD; printf 'seed=42 '; printf '%q ' "$@"; printf '\n'; } >> "logs/$name.log"
    "$@" 2>&1 | tee -a "logs/$name.log"
}
group() {
    local state=0
    for pid in "$@"; do wait "$pid" || state=$?; done
    return "$state"
}
stage() {
    "$py" -c 'import sys,time; from prepare import atomic; atomic("work/prepare-progress.json",dict(stage=sys.argv[1],done=int(sys.argv[2]),total=int(sys.argv[3]),updated=time.time()))' "$@"
}
if [[ -L work/assets/embedding ]]; then
    mkdir -p "$(readlink work/assets/embedding)"
fi
run read-data bash scripts/cpu_prepare.sh
# Prepare the exact inputs for both GPU shards while model weights are downloading.
pretokenize() {
    run tokenizer-files "$py" scripts/fetch_inputs.py embedding-tokenizer || return
    run tokens-0 env CUDA_VISIBLE_DEVICES="" "$py" -m quantizer.embedding tokenize --rank 0 --world 2 &
    local first_tokens=$!
    run tokens-1 env CUDA_VISIBLE_DEVICES="" "$py" -m quantizer.embedding tokenize --rank 1 --world 2 &
    local second_tokens=$!
    group "$first_tokens" "$second_tokens"
}
stage prepare-model-and-text 1 6
pretokenize &
tokens_pid=$!
run inputs "$py" scripts/fetch_inputs.py embedding base &
inputs_pid=$!
group "$tokens_pid" "$inputs_pid"
stage embedding-smoke 1 6
run embed-smoke env CUDA_VISIBLE_DEVICES=0 "$py" -m quantizer.embedding embed --smoke
stage embedding-dual 2 6
run embed-0 env CUDA_VISIBLE_DEVICES=0 "$py" -m quantizer.embedding embed --rank 0 --world 2 &
first=$!
run embed-1 env CUDA_VISIBLE_DEVICES=1 "$py" -m quantizer.embedding embed --rank 1 --world 2 &
second=$!
group "$first" "$second"
run merge "$py" -m quantizer.embedding merge --world 2
stage quantizer-smoke 3 6
run smoke-rqvae env CUDA_VISIBLE_DEVICES=0 "$py" -m quantizer.train rqvae --smoke &
first=$!
run smoke-nrl env CUDA_VISIBLE_DEVICES=1 "$py" -m quantizer.train nrl --smoke &
second=$!
run smoke-balanced env CUDA_VISIBLE_DEVICES="" "$py" -m quantizer.train balanced --smoke --device cpu &
third=$!
group "$first" "$second" "$third"
stage quantizer-comparison 4 6
run rqvae env CUDA_VISIBLE_DEVICES=0 "$py" -m quantizer.train rqvae &
first=$!
run nrl env CUDA_VISIBLE_DEVICES=1 "$py" -m quantizer.train nrl &
second=$!
run balanced env CUDA_VISIBLE_DEVICES="" "$py" -m quantizer.train balanced --device cpu &
third=$!
group "$first" "$second" "$third"
stage quantizer-report 5 6
run publish "$py" -m quantizer.train publish
run quantizer-report "$py" scripts/plot_quantization.py
stage quantizer-ready 6 6

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
mkdir -p work/setup logs
exec 8>work/setup/prepare-data.lock
flock 8
bash scripts/setup_env.sh
.venv/bin/python -u scripts/fetch_inputs.py amazon
.venv/bin/python -u prepare.py

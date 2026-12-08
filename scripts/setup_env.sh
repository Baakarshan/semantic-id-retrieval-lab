#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/setup
exec 9>work/setup/environment.lock
flock 9
if [[ ! -e .venv/bin/python ]]; then
    src="${REFERENCE_ENV:-/root/ace-dec08/.venv}"
    if [[ -x "$src/bin/python" ]]; then
        cp -aL --link "$(readlink -f "$src")" .venv 2>/dev/null || {
            # Packages are immutable; copy symlinks as symlinks for portability across volumes.
            cp -a "$(readlink -f "$src")"/. .venv/
        }
    else
        python3.11 -m venv .venv
        .venv/bin/python -m pip install -r requirements.txt
    fi
fi
.venv/bin/python - <<'PY'
import sys
from importlib.metadata import version
from packaging.version import Version
assert sys.version_info[:2]==(3,11)
assert version('transformers')=='4.57.1'
assert Version(version('torch'))>=Version('2.6')
import torch, sklearn, scipy, matplotlib
from transformers import AutoModel,AutoTokenizer
print(sys.prefix,torch.__version__,version('transformers'))
PY

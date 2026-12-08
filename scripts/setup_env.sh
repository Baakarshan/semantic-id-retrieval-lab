#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/setup
exec 9>work/setup/environment.lock
flock 9
if [[ ! -e .venv/bin/python ]]; then
    src="${REFERENCE_ENV:-/root/ace-dec08/.venv}"
    if [[ -x "$src/bin/python" ]]; then
        "$src/bin/python" -m venv --without-pip .venv
        source_packages=$("$src/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        local_packages=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
        echo "$source_packages" > "$local_packages/frozen-research-runtime.pth"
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

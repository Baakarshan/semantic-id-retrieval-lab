"""Fetch the minimal source subset from the pinned MiniOneRec Git commit."""

import hashlib
import json
from pathlib import Path
import tempfile
import os
import urllib.request
from prepare import UPSTREAM

ROOT = Path("work/upstream/MiniOneRec")


def ensure():
    for name, expected in json.loads(
        Path("configs/cf-upstream-sha256.json").read_text()
    ).items():
        dest = ROOT / name
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
            continue
        url = (
            f"https://raw.githubusercontent.com/AkaliKong/MiniOneRec/{UPSTREAM}/{name}"
        )
        raw = urllib.request.urlopen(url, timeout=35).read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Upstream hash mismatch {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        os.replace(out.name, dest)
    return ROOT / "rq"


if __name__ == "__main__":
    ensure()

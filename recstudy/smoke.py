"""Verify all smoke arms before retiring their disposable copies of the weights."""
import json
import shutil
from pathlib import Path
from .data import write


def finalize():
    roots = [Path("work/smoke-trials") / arm for arm in ("sft", "sft-nrl", "grpo-42", "anchor-42")]
    receipts = []
    for root in roots:
        training = json.loads((root / "trained.json").read_text())
        evaluation = json.loads((root / "evaluation.json").read_text())
        if not (training["finite"] and training["steps"] == 100 and training["smoke"]
                and evaluation["complete"] and evaluation["n"] > 0 and evaluation["cc"] == 0
                and evaluation["training"] == training):
            raise ValueError(f"Smoke receipt mismatch for {root}")
        receipts.append({"arm": training["arm"], "steps": training["steps"],
                         "loss_first": training["loss_first"], "loss_last": training["loss_last"],
                         "rollout_hits": training["rollout_hits"], "evaluation_requests": evaluation["n"]})
    write("experiments/training_smoke.json", {"complete": True, "arms": receipts})
    for root in roots:
        if (root / "weights").is_dir():
            shutil.rmtree(root / "weights")


if __name__ == "__main__":
    finalize()

"""Rebuild the public training ledger from completed aggregate evaluations."""
import csv
import json
import os
import tempfile
from pathlib import Path

CUTOFFS = (3, 5, 10, 50, 100, 200, 500)
BEAM_METRICS = ("hr5", "hr10", "hr20", "ndcg5", "ndcg10", "ndcg20")


def publish():
    directory = Path("experiments")
    directory.mkdir(exist_ok=True)
    columns = [
        "arm", "seed", "requests", "train_steps", "train_seconds", "peak_gib",
        *(f"Hit@{k}" for k in CUTOFFS), "NDCG@10",
        *(f"beam_{key}" for key in BEAM_METRICS), "cc",
    ]
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", newline="", delete=False) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for path in sorted(Path("work/trials").glob("*/evaluation.json")):
            record = json.loads(path.read_text())
            if not record["complete"]:
                continue
            run, exact, beam = record["training"], record["exact"], record["beam50"]
            writer.writerow([
                run["arm"], run["seed"], record["n"], run["steps"],
                run.get("wall_seconds", run["wall_seconds_session"]), run["peak_gib"],
                *(exact[f"hit{k}"] for k in CUTOFFS), exact["ndcg10"],
                *(beam[key] for key in BEAM_METRICS), record["cc"],
            ])
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, directory / "results_ledger.csv")


if __name__ == "__main__":
    publish()

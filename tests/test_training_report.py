import csv
from pathlib import Path

from recstudy.data import read, write
from recstudy.evaluate import KS
from recstudy.report import main
from recstudy.train import directory


def test_three_arm_paired_reporting_and_figure_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for arm, seeds in (("sft", [42]), ("sft-nrl", [42]), ("grpo", [42, 2024, 2025]), ("anchor", [42, 2024, 2025])):
        for seed in seeds:
            path = directory(arm, seed, smoke=False)
            for i in range(3):
                write(path / "requests" / f"{i:07d}.json",
                      {"request": i, "user": i // 2, "target": i, "rank": 1 + i, "beam_rank": 1 + i})
            write(path / "evaluation.json", {
                "complete": True, "full_catalogue": 12, "n": 3, "cc": 0,
                "exact": {**{f"hit{k}": 1 for k in KS}, "ndcg10": .71},
                "training": {"arm": arm, "seed": seed, "steps": 4, "wall_seconds_session": 2, "peak_gib": 1,
                             "training_window": None, "train_examples": 3, "starting_weights_sha256": "base" if arm.startswith("sft") else "sft-checkpoint",
                             "weights_sha256": "sft-checkpoint" if arm=="sft" else arm,
                             "sid_sha256": "nrl" if arm=="sft-nrl" else "rqvae",
                             "quantizer": "nrl" if arm=="sft-nrl" else "rqvae"},
                "beam50": {f"{m}{k}": 1 for m in ("hr", "ndcg") for k in (5, 10, 20)},
            })
    write("experiments/quantization.json",{"arms":{arm:{"mse":1., "fraction_excess_triples":0.,
          "final_collision_rate":0., "codebook_utilization":[.1,.5,.6]} for arm in ("rqvae","nrl","balanced")}})
    main()
    summary = read("experiments/summary.json")
    assert summary["n"] == 3 and summary["real_users"] == 2 and summary["complete"]
    assert all(v["lo"] == v["hi"] == 0 for v in summary["comparisons"]["grpo-sft"].values())
    assert len(list(csv.DictReader(Path("experiments/results_ledger.csv").open()))) == 8
    assert len(list(Path("docs/figures").glob("*.png"))) == 3
    assert len(list(Path("docs/figures").glob("*.svg"))) == 3
    assert "## 6." in Path("docs/training-report.md").read_text()

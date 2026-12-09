"""Verify the 100-update real-data experiment before the formal long run."""
from cfstudy.protocol import run_dir
from recstudy.data import read, write


def verify():
    sft = read(run_dir("sft-balanced",42,True)/"trained.json")
    controls = [read(run_dir("raw",seed,True)/"trained.json") for seed in (42,43)]
    valid = (sft["steps"] == 100 and sft["length_gate"]["truncated_target_sids"] == 0
             and all(r["smoke"] and r["steps"] == 100 and r["invalid_candidates"] == 0
                     and r["verified_unique_legal_candidates"] == 16 and len(r["first_ten"]) == 10
                     and r["source_weights_sha256"] == sft["weights_sha256"] for r in controls))
    histories = [tuple(s["requests"] for s in r["first_ten"]) for r in controls]
    outputs = [tuple(s["candidates"] for s in r["first_ten"]) for r in controls]
    if not valid or histories[0] == histories[1] or outputs[0] == outputs[1]:
        raise ValueError("Smoke, deterministic beam legality, or independent-seed trajectory check failed")
    write("experiments/cf/acceptance.json",dict(passed=True, steps=100, CC=0,
              seeds=[42,43], length=sft["length_gate"], optimizer_seconds_per_step=[r["seconds"]/100 for r in controls],
              differing_first_ten_prompts=sum(a!=b for a,b in zip(*histories)),
              differing_first_ten_candidate_groups=sum(a!=b for a,b in zip(*outputs)),
              source_weights_sha256=sft["weights_sha256"]))


if __name__=="__main__":
    verify()

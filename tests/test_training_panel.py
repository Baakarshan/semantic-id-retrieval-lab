from recstudy.data import CUTOFF, clip_target_pair, quantizer_for, recent_requests, sid_file


def test_recent_window_handles_unsorted_rows_and_timestamp_ties():
    rows=[{"timestamp": n % 3, "id": n} for n in range(20002)]
    recent=recent_requests(rows)
    assert len(recent)==20000 and [r["id"] for r in recent if r["timestamp"]==0][0]==6
    assert all(a["timestamp"] <= b["timestamp"] for a,b in zip(recent,recent[1:]))
    assert [x["id"] for x in recent if x["timestamp"]==2]==list(range(2,20002,3))


def test_sft_lineage_and_response_only_cutoff():
    ids=list(range(400))
    target=list(range(64))
    prompt,body=clip_target_pair(ids,target)
    assert body==target and len(prompt)+len(body)+1==CUTOFF and prompt[-1]==399
    assert {quantizer_for(arm) for arm in ("sft","grpo","anchor")}=={"rqvae"}
    assert sid_file("sft-nrl").parts[-2:] == ("nrl","sid.json")

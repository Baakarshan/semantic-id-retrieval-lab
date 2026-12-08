"""Independent exact-evaluation workers, calibrated on validation requests per GPU."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack
import fcntl
import multiprocessing
import os
from pathlib import Path
import time

import torch

from .data import Corpus, DATA, read, rows, sid_file, stage, write
from .evaluate import choose_chunk, publish, score_row, verify_inputs
from .search import Trie
from .train import directory, setup


def initialize_worker(card, arm, seed):
    global model, corpus, trie, chunk, parts
    torch.set_num_threads(1)
    torch.cuda.set_device(card)
    torch.backends.cuda.matmul.allow_tf32 = True
    folder = directory(arm, seed, False)
    parts = folder / "requests"
    model, tokenizer = setup(folder / "weights", arm)
    model.eval()
    corpus = Corpus(tokenizer, arm)
    trie = Trie(corpus.paths, tokenizer.eos_token_id)
    # The first worker calibrates before any other worker starts on this card.
    chunk = choose_chunk(folder, card, model, trie, corpus)


def ready():
    return chunk


@torch.inference_mode()
def score(index, validation):
    row = corpus.queries["valid" if validation else "test"][index]
    result = score_row(model, trie, corpus.prompt(row), row["item"], chunk, audit=validation)
    if validation:
        return result
    position, beam_position, invalid = result
    write(parts / f"{index:07d}.json", dict(request=index, user=row["user"], target=row["item"],
                                            rank=position, beam_rank=beam_position, cc=invalid))
    return index


def run_card(card, cards, arm, seed, pending, folder, progress):
    policy_file = folder / f"request-workers-{card}.json"
    cpus = len(os.sched_getaffinity(0))
    maximum = min(8, max(1, cpus // (cards * 2)))
    with ExitStack() as stack:
        lanes = []

        def resize(count):
            while len(lanes) > count:
                lanes.pop().shutdown()
            starting = []
            while len(lanes) < count:
                pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=initialize_worker, initargs=(card, arm, seed))
                stack.callback(pool.shutdown)
                lanes.append(pool)
                starting.append(pool.submit(ready))
            for future in starting:
                future.result()

        resize(1)
        if policy_file.exists():
            policy = read(policy_file)
        else:
            trials = []
            best = 1
            best_rate = 0
            expected = None
            for count in (1, 2, 4, 8):
                if count > maximum:
                    break
                try:
                    resize(count)
                    # Warm all resident contexts and compare the same four requests in every trial.
                    warm = [lane.submit(score, i % 4, True) for i, lane in enumerate(lanes)]
                    for future in warm:
                        future.result()
                    size = max(4, count)
                    started = time.monotonic()
                    futures = [lanes[i % count].submit(score, i % 4, True) for i in range(size)]
                    result = [f.result() for f in futures]
                    seconds = time.monotonic() - started
                except torch.OutOfMemoryError:
                    trials.append(dict(workers=count, status="oom"))
                    break
                if expected is None:
                    expected = result[:4]
                equal = result == [expected[i % 4] for i in range(size)]
                rate = size / seconds
                trials.append(dict(workers=count, seconds=seconds, requests_s=rate,
                                   exact_scores_and_beam_match=equal))
                print(f"GPU {card} · {count} workers · {rate:.3f} requests/s · match={equal}", flush=True)
                if not equal or (count > 1 and rate < 1.03 * best_rate):
                    break
                best = count
                best_rate = rate
            policy = dict(selected=best, trials=trials, validation_indices=[0,1,2,3],
                          identity=read(folder / "evaluation-input.json"))
            write(policy_file, policy)
        if policy["identity"] != read(folder / "evaluation-input.json"):
            raise ValueError("Stale concurrency policy")
        count = min(maximum, policy["selected"])
        while True:
            resize(count)
            # Each card owns its original index parity and each row is issued to a single lane.
            remaining = (i for i in pending if not (folder/"requests"/f"{i:07d}.json").is_file())
            active = {}
            try:
                for lane in lanes:
                    i = next(remaining, None)
                    if i is not None:
                        active[lane.submit(score, i, False)] = lane
                while active:
                    finished, _ = wait(active, return_when=FIRST_COMPLETED)
                    for f in finished:
                        lane = active.pop(f)
                        done = f.result()
                        progress(card, done, count)
                        i = next(remaining, None)
                        if i is not None:
                            active[lane.submit(score, i, False)] = lane
                break
            except torch.OutOfMemoryError:
                if count == 1:
                    raise
                wait(active)
                count = max(1, count // 2)
                policy.update(selected=count, recovery="production OOM")
                write(policy_file, policy)


def evaluate(arm, seed):
    from threading import Lock
    folder = directory(arm, seed, False)
    if (folder/"evaluation.json").is_file():
        return
    with (folder/"evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder/"evaluation.json").is_file():
            return
        training = read(folder/"trained.json")
        verify_inputs(folder, arm, training)
        split = rows(DATA/"test.jsonl")
        parts = folder/"requests"
        parts.mkdir(exist_ok=True)
        pending = [i for i in range(len(split)) if not (parts/f"{i:07d}.json").is_file()]
        cards = torch.cuda.device_count()
        if cards != 2:
            raise RuntimeError("Formal evaluation expects both assigned GPUs")
        saved = len(split) - len(pending)
        stage(f"{arm} {seed} 评测并发试速（验证集）", saved, len(split))
        since = None
        first_completed = None
        updates = 0
        guard = Lock()
        active = {}
        def progress(card, index, workers):
            nonlocal since, first_completed, updates
            with guard:
                active[card] = workers
                updates += 1
                now = time.monotonic()
                if since is None:
                    since = now
                    first_completed = updates
                if updates == 1 or updates % 4 == 0:
                    stage(f"{arm} {seed} test exact + beam50", saved+updates, len(split),
                          workers_per_gpu=active, last_request=index,
                          requests_s=(updates-first_completed)/max(.001, now-since))
        with ThreadPoolExecutor(cards) as pool:
            jobs = [pool.submit(run_card, card, cards, arm, seed,
                                [i for i in pending if i%cards == card], folder, progress)
                    for card in range(cards)]
            for f in jobs:
                f.result()
        publish(folder, arm, training, "test", split, len(read(sid_file(arm))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("seed", type=int)
    args = p.parse_args()
    evaluate(args.arm, args.seed)

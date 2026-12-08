"""Reproducible comparison of residual quantizers and publication of a frozen SID tree."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import torch
from prepare import atomic
from quantizer.model import Quantizer

ROOT = Path('work/quant')
ARMS = ('rqvae', 'nrl', 'balanced')
SEED = 42
EPOCHS = 2000
BATCH = 20480
PATIENCE = 10


def save_binary(path, produce):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        produce(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def canonical_paths(codes):
    keys = list(map(tuple, codes.tolist()))
    counts = Counter(keys)
    ordinals = Counter()
    names = []
    for key in keys:
        sid = [f'<{prefix}_{c}>' for prefix, c in zip('abc', key)]
        if counts[key] > 1:
            sid.append(f'<d_{ordinals[key]}>')
            ordinals[key] += 1
        names.append(sid)
    assert len(set(map(tuple, names))) == len(names)
    return names, (len(keys) - len(counts)) / len(keys)


def profile_reference(model, example, nrl):
    # Same item order and optimizer batch at every trial. No optimizer step during measurement.
    trials = []
    cpu = example.device.type == 'cpu'
    for size in sorted({min(len(example), s) for s in [2048, 4096, 8192, BATCH]}):
        try:
            begin = time.perf_counter()
            model.zero_grad(set_to_none=True)
            for block in example.split(size):
                loss = model(block, nrl)[0]
                (loss * (len(block) / len(example))).backward()
            if not cpu:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            if all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
                trials.append(dict(micro=size, rows_s=len(example) / elapsed))
        except torch.cuda.OutOfMemoryError:
            break
        finally:
            model.zero_grad(set_to_none=True)
            if not cpu:
                torch.cuda.empty_cache()
    if not trials:
        raise RuntimeError("No finite microbatch calibration")
    return max(trials, key=lambda row: row['rows_s'])['micro'], trials


def fit_neural(data, train, validation, folder, fingerprint, arm, smoke, device):
    nrl = arm == 'nrl'
    torch.manual_seed(SEED)
    all_rows = torch.from_numpy(data).to(device)
    train_ids = torch.as_tensor(train, device=device)
    rows = all_rows[train_ids]
    validation_rows = all_rows[torch.as_tensor(validation, device=device)]
    model = Quantizer(data.shape[1]).to(device)
    model.initialize(rows[:8192])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    path = folder / 'checkpoint.pt'
    start = 0
    errors = []
    val_errors = []
    best_mse = float('inf')
    best_epoch = 0
    best_model = None
    stale = 0
    saved_seconds = 0
    begin = time.monotonic()
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved['signature'] != fingerprint:
            raise ValueError("Checkpoint signature mismatch")
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['epoch']
        errors = saved['errors']
        saved_seconds = saved['total_s']
        best_mse, best_epoch, best_model, stale, val_errors = saved['validation']
    epochs = 100 if smoke else EPOCHS
    micro, trials = profile_reference(model, rows[:BATCH], nrl)
    last = start
    for epoch in range(start + 1, epochs + 1):
        if not smoke and stale >= PATIENCE:
            break
        last = epoch
        rng = torch.Generator(device=device).manual_seed(SEED + epoch)
        permutation = torch.randperm(len(rows), generator=rng, device=device)
        mean_error = torch.zeros((), device=device)
        for group in permutation.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            for indices in group.split(micro):
                loss, mse, _ = model(rows[indices], nrl)
                (loss * (len(indices) / len(group))).backward()
                mean_error += mse.detach() * (len(indices) / len(rows))
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
        if epoch <= 10 or epoch % 10 == 0:
            errors.append([epoch, float(mean_error)])
        if epoch % 10 == 0 or epoch == epochs:
            with torch.inference_mode():
                val_mse=sum(float(model(block,nrl)[1]) * len(block) for block in validation_rows.split(micro))/len(validation_rows)
            val_errors.append([epoch,val_mse])
            if val_mse < best_mse * (1-1e-5):
                best_mse, best_epoch, stale = val_mse, epoch, 0
                best_model = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
            else:
                stale += 1
            seconds = saved_seconds + time.monotonic() - begin
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                         errors=errors, signature=fingerprint, total_s=seconds,
                         validation=(best_mse,best_epoch,best_model,stale,val_errors))
            save_binary(path, lambda f: torch.save(state, f))
            atomic(folder/'progress.json', dict(stage=arm, done=epoch, total=epochs, elapsed_s=seconds,
                   grad_norm=float(grad), mse=float(mean_error), validation_mse=val_mse,
                   best_epoch=best_epoch, validations_without_improvement=stale, updated=time.time()))
    if smoke and not np.mean([v for _, v in errors[-3:]]) < np.mean([v for _, v in errors[:3]]):
        raise RuntimeError(f"Smoke reconstruction loss failed to improve: {errors[:3]} .. {errors[-3:]}")
    assignments = []
    model.load_state_dict(best_model)
    squared = 0
    model.eval()
    with torch.inference_mode():
        for group in all_rows.split(micro):
            _, mse, codes = model(group, nrl)
            assignments.append(codes.cpu().numpy())
            squared += float(mse) * len(group)
    info = dict(epochs=last, max_epochs=epochs, best_epoch=best_epoch, best_validation_mse=best_mse,
                validation_trace=val_errors, patience=PATIENCE, batch_size=BATCH, rate=0.001, precision='FP32', nrl_weight=int(nrl),
                micro=micro, trials=trials, elapsed_s=saved_seconds + time.monotonic() - begin,
                peak_gib=torch.cuda.max_memory_allocated()/2**30 if device == 'cuda' else 0,
                reconstruction_trace=errors)
    return np.concatenate(assignments), squared/len(all_rows), info


def train_arm(arm, smoke, device):
    with np.load('work/embedding/catalog.npz', allow_pickle=False) as cache:
        all_rows = cache['embedding']
        emb_sig = str(cache['signature'])
    train = np.array(json.loads(Path('work/data/train_items.json').read_text()), dtype=int)
    if len(train) != len(np.unique(train)) or len(train) < 256:
        raise ValueError('Insufficient or repeated training items')
    if smoke:
        selected = train[np.random.default_rng(SEED).permutation(len(train))[:500]]
        all_rows = all_rows[selected]
        validation = np.arange(min(50,len(selected)-256))
        train = np.arange(len(validation),len(selected))
    else:
        val_targets = sorted({json.loads(line)['item'] for line in Path('work/data/valid.jsonl').open()})
        take = min(512, max(1,len(train)//10), len(val_targets), len(train)-256)
        validation = np.sort(np.random.default_rng(SEED).choice(val_targets,take,replace=False))
        train = np.setdiff1d(train,validation)
    if not len(validation) or np.intersect1d(validation,train).size:
        raise ValueError('Empty or overlapping quantizer validation panel')
    code_hash = hashlib.sha256()
    for source in ('train.py', 'model.py', 'balanced.py'):
        code_hash.update((Path(__file__).parent / source).read_bytes())
    signature = hashlib.sha256((emb_sig + arm + str(smoke) + code_hash.hexdigest()).encode()+train.tobytes()+validation.tobytes()).hexdigest()
    folder = ROOT / ('smoke' if smoke else 'full') / arm
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'metrics.json').exists():
        metrics = json.loads((folder/'metrics.json').read_text())
        if metrics['signature'] != signature or not (folder/'codes.npz').exists():
            raise RuntimeError("Invalid quantization receipt")
        return
    if arm == 'balanced':
        from quantizer.balanced import quantize
        from threadpoolctl import threadpool_limits
        from scipy.spatial.distance import cdist
        begin = time.monotonic()
        def notify(done, total):
            atomic(folder/'progress.json', dict(stage=arm, done=done, total=total, updated=time.time()))
        candidates = []
        probe = all_rows[train[:min(1024,len(train))]]
        for num in (1, 2, 4, 8):
            with threadpool_limits(num):
                stamp = time.monotonic()
                np.matmul(probe, probe[:256].T)
                candidates.append((time.monotonic()-stamp,num))
        threads = min(candidates)[1]
        with threadpool_limits(threads):
            codes, mse, objects = quantize(all_rows, train, notify, validation=validation)
        save_binary(folder/'codebooks.npz', lambda f: np.savez(f, **objects))
        info = dict(algorithm='train-only PCA and balanced residual Lloyd with validation distortion early stopping',
                    best_iterations=objects['best_iterations'].tolist(),iterations=objects['iterations'].tolist(),
                    epoch_cap=2000, best_validation_mse_per_level=objects['validation_mse'].tolist(),
                    cpu_threads=threads, thread_trials=candidates, elapsed_s=time.monotonic()-begin, peak_gib=0)
    else:
        codes, mse, info = fit_neural(all_rows, train, validation, folder, signature, arm, smoke, device)
    paths, collision = canonical_paths(codes)
    assert len(codes) == len(all_rows) and codes.shape[1] == 3 and np.isfinite(mse)
    if codes.min() < 0 or codes.max() >= 256:
        raise ValueError('Invalid code')
    save_binary(folder/'codes.npz', lambda f: np.savez(f, codes=codes))
    atomic(folder/'sid.json',paths)
    stats = dict(signature=signature, embedding_signature=emb_sig, arm=arm, seed=SEED, items=len(paths),
                 train_items=len(train), validation_items=len(validation),
                 validation_item_sha256=hashlib.sha256(validation.tobytes()).hexdigest(),
                 sid_sha256=hashlib.sha256((folder/'sid.json').read_bytes()).hexdigest(),mse=mse, fraction_excess_triples=collision,
                 fraction_needing_ordinal=sum(len(p)==4 for p in paths)/len(paths), final_collision_rate=0,
                 codebook_utilization=[len(np.unique(v))/256 for v in codes.T],
                 train_codebook_utilization=[len(np.unique(v))/256 for v in codes[train].T], **info)
    atomic(folder/'metrics.json', stats)
    atomic(folder/'progress.json', dict(stage=arm, done=1, total=1, completed=True, updated=time.time()))


def publish():
    full = ROOT/'full'
    metrics = {a:json.loads((full/a/'metrics.json').read_text()) for a in ARMS}
    signatures = {m['embedding_signature'] for m in metrics.values()}
    if len(signatures) != 1:
        raise ValueError("Mismatched source embeddings")
    chosen = 'rqvae'
    with np.load(full/chosen/'codes.npz') as handle:
        codes = handle['codes']
    paths, _ = canonical_paths(codes)
    if len(paths) != metrics[chosen]['items']:
        raise ValueError("SID count mismatch")
    atomic(ROOT/'sid.json', paths)
    atomic('experiments/quantization.json', dict(arms=metrics, selected=chosen,
           selection='Precommitted RQ-VAE for main SFT/RL and independent NRL SID for comparison SFT',
           sid_sha256=hashlib.sha256((ROOT/'sid.json').read_bytes()).hexdigest(),
           commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=[*ARMS, 'publish'])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', default='cuda', choices=['cpu','cuda'])
    args = parser.parse_args()
    if args.mode == 'publish':
        publish()
    else:
        train_arm(args.mode, args.smoke, args.device)

"""Score the external benchmark with the frozen TimeRCD and DADA adapters."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_external import DATASETS, dev, evaluate, hit_curve, samples
from example_method import score_windowed


def digest(path):
    with path.open('rb') as handle:
        h = sha256()
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def anomaly_labels(path, dataset):
    if dataset != 'swat_a1':
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {str(name): np.asarray(data[f'label__{name}']).ravel()
                for name in data['names']}


def build(method, checkpoint):
    from context import build_score

    window = {'TimeRCD': 5000, 'DADA': 100}[method]   # changed from the student's 2000: same window as RootRCD
    native = build_score(method, checkpoint, window)

    def score(raw, check):
        if method == 'TimeRCD':
            return score_windowed(raw, lambda x: native(x)[1], window)
        end = len(raw) // window * window
        if not end:
            return native(raw, verify_public=check)[1]
        # Batch up to ten native windows without changing their normalization.
        chunk = 10 * window
        parts = [native(raw[i:min(i + chunk, end)], verify_public=check and i == 0)[1]
                 for i in range(0, end, chunk)]
        if end < len(raw):
            parts.append(native(raw[-window:])[1][-(len(raw) - end):])
        return np.concatenate(parts)

    return score, window


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=('TimeRCD', 'DADA', 'dev'))
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('input_hash')
    parser.add_argument('reference', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--checkpoint-hash')
    args = parser.parse_args()
    start = time.monotonic()
    path = args.data / f'{args.dataset}.npz'
    assert digest(path) == args.input_hash
    labels = anomaly_labels(path, args.dataset)
    with args.reference.open() as handle:
        expected = {r['metric']: r for r in csv.DictReader(handle)
                    if r['dataset'] == args.dataset and r['model'] == 'dev'}
    assert {'CH@1', 'CH@3'} <= expected.keys()
    if args.method == 'dev':
        score, window = None, None
    else:
        import torch
        assert digest(args.checkpoint) == args.checkpoint_hash and torch.cuda.is_available()
        torch.set_num_threads(4)
        torch.manual_seed(72)
        score, window = build(args.method, args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    rows, sanity, manifest = {}, [], {}
    score_dir = args.out / 'scores'
    if score is not None:
        score_dir.mkdir()
    for i, (name, raw, root) in enumerate(samples(args.data, args.dataset)):
        assert raw.ndim == 2 and raw.shape == root.shape and name not in rows
        assert np.isfinite(raw).all() and np.isin(root, [0, 1]).all() and root.any(), name
        root = np.asarray(root, dtype=bool)
        ds = dev(raw)
        dev_ch = hit_curve(ds.max(0), root.any(0), 3)
        sanity.append((float(dev_ch[0]), float(dev_ch[-1])))
        if score is None:
            continue
        cell = score(np.asarray(raw, dtype=np.float32), i == 0)
        assert cell.shape == raw.shape and np.isfinite(cell).all(), name
        targets = labels[name.removeprefix('swat_a1_')] if labels else root.any(1)
        assert targets.shape == (len(raw),) and np.isin(targets, [0, 1]).all(), name
        tick = cell.max(1)
        metrics = evaluate(cell, root)
        has_both = targets.any() and not targets.all()
        metrics.update(
            AD_tick_AUROC=float(roc_auc_score(targets, tick)) if has_both else None,
            AD_tick_AP=float(average_precision_score(targets, tick)) if has_both else None,
            AD_positive_ticks=int(targets.sum()),
        )
        cache = score_dir / f'{i:04d}.npz'
        np.savez_compressed(cache, cell=np.asarray(cell, dtype=np.float32), tick=np.asarray(tick, dtype=np.float32))
        manifest[name] = dict(file=str(cache.relative_to(args.out)), sha256=digest(cache))
        rows[name] = metrics
        if i % 100 == 0:
            print('SCORED', i, name, flush=True)
    for index, key in enumerate(('CH@1', 'CH@3')):
        assert len(sanity) == int(expected[key]['n'])
        assert abs(mean(row[index] for row in sanity) - float(expected[key]['value'])) < 1e-12, key
    if rows:
        summary = {}
        for key in next(iter(rows.values())):
            if key in ('C', 'T', 'n_roots', 'AD_positive_ticks'):
                continue
            values = [r[key] for r in rows.values() if r[key] is not None]
            n = len(values)
            summary[key] = dict(mean=mean(values) if n else None,
                                n=n, sem=stdev(values) / n**0.5 if n > 1 else None)
        write_json(args.out / f'{args.dataset}.json', rows)
        write_json(args.out / 'summary.json', {args.dataset: {k: v['mean'] for k, v in summary.items()} |
                   {'n': len(rows)}})
        write_json(args.out / 'verification.json', dict(dataset=args.dataset, method=args.method,
                   window=window, checkpoint_sha256=args.checkpoint_hash, input_sha256=args.input_hash,
                   source_sha256=digest(Path(__file__)), score_kind='anomaly score',
                   ad_labels='SWaT attack labels' if labels else 'union of injection intervals (proxy)',
                   dataset_rows_sha256=digest(args.out / f'{args.dataset}.json'), aggregate=summary,
                   samples=len(rows), dev_reference_passed=True, caches=manifest,
                   elapsed_seconds=time.monotonic() - start))
    else:
        write_json(args.out / 'dev.json', dict(samples=len(sanity), dev_reference_passed=True))
    print('VERIFIED', args.method, args.dataset, len(sanity), flush=True)


if __name__ == '__main__':
    main()

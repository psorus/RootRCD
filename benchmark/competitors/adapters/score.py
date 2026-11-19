"""Train19 native inference and benchmark metrics on pinned inputs."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from run import digest, evaluate, scorer

HERE = Path(__file__).resolve().parent
KS = (1, 5, 10)


def train19(checkpoint, window):
    import torch

    source = HERE / 'upstream/run_train19.py'
    sys.path.insert(0, str(source.parent))
    tree = ast.parse(source.read_text(), filename=str(source))
    # The author imports CSV-benchmark metrics for main(); inference doesn't use them.
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module == 'metrics')
    ]
    os.environ.update(WINDOWS=str(window), PAD_ZEROS='0', DROP_CONST='1')
    upstream = {'__name__': 'train19_upstream'}
    exec(compile(tree, str(source), 'exec'), upstream)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    arch = state['arch']
    assert arch['num_classes'] == 3, arch
    upstream['TIME_ALIGNED_ROPE'] = arch['time_aligned_rope']
    model = upstream['TimeSeriesPretrainModel'](upstream['make_config'](arch), num_classes=3)
    model.load_state_dict(state['model_state_dict'], strict=True)
    model = model.to(upstream['DEVICE']).eval()
    del state
    print('STRICT_LOAD', arch, flush=True)

    @torch.inference_mode()
    def score(raw, verify_public=False):
        raw = np.nan_to_num(np.asarray(raw, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        ticks, channels = raw.shape
        assert 0 < channels <= upstream['MAX_FEATURES']
        root = np.zeros(raw.shape, np.float32)
        anomaly = np.zeros_like(root)
        detection = np.zeros((ticks, len(upstream['AGGS'])), np.float64)
        active = np.zeros(raw.shape, dtype=bool)
        for start in range(0, ticks, window):
            count = min(window, ticks - start)
            first = min(start, max(0, ticks - window))
            segment = raw[first:first + window]
            keep = np.flatnonzero(segment.std(axis=0) > upstream['CONST_EPS'])
            if not len(keep):
                continue
            x = torch.from_numpy(segment[:, keep][None]).to(upstream['DEVICE'])
            valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
            x = upstream['normalize_windows'](x, valid)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=upstream['USE_AMP']):
                logits = model.anomaly_head(model(x))
            assert logits.shape == (1, len(segment), len(keep), 3)
            log_prob = torch.nn.functional.log_softmax(logits.float(), dim=-1)
            offset = start - first
            tail = slice(offset, offset + count)
            dest = slice(start, start + count)
            root[dest, keep] = log_prob[0, tail, :, 1].exp().cpu().numpy()
            anomaly[dest, keep] = log_prob[0, tail, :, 1:].exp().sum(-1).cpu().numpy()
            active[dest, keep] = True
            detection[dest] = upstream['channel_scores'](logits)[0, tail].cpu().numpy()
        assert np.isfinite(root).all() and np.isfinite(anomaly).all() and np.isfinite(detection).all()
        assert ((root >= 0) & (root <= anomaly + 2e-6) & (anomaly <= 1 + 2e-6)).all()
        np.testing.assert_allclose(anomaly.max(1), detection[:, 0], rtol=2e-5, atol=2e-6)
        if verify_public:
            public = upstream['run_mine'](model, raw)
            np.testing.assert_allclose(detection, public, rtol=2e-5, atol=2e-6)
        return root, anomaly, active

    return score


def hit(scores, root_index, k):
    value = scores[root_index]
    higher = int((scores > value).sum())
    tied = int((scores == value).sum())
    return max(0.0, min(1.0, (k - higher) / tied))


def auc(labels, scores):
    assert labels.shape == scores.shape
    truth = labels.ravel()
    if truth.any() and not truth.all():
        value = float(roc_auc_score(truth, scores.ravel()))
        assert np.isfinite(value)
        return value
    return None


def summarize(rows):
    groups = {}
    for row in rows:
        for group in ('all', row['group']):
            groups.setdefault(group, []).append(row['metrics'])
    result = {}
    for group, metrics in groups.items():
        result[group] = {}
        for key in sorted(set().union(*(m.keys() for m in metrics))):
            values = [m[key] for m in metrics if m.get(key) is not None]
            if values:
                result[group][key] = {
                    'mean': float(np.mean(values)), 'n': len(values),
                    'sem': float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None,
                }
    return result


def partbench(data, score, output, smoke):
    with np.load(data, allow_pickle=False) as arrays:
        fields = {key: arrays[key] for key in arrays.files}
    raw, masks, labels = (fields[k] for k in ('x', 'mask', 'labels'))
    assert raw.shape == labels.shape and raw.shape[:1] + raw.shape[2:] == masks.shape
    np.testing.assert_array_equal(masks.sum(1), fields['n_channels'])
    assert np.isin(labels, [0, 1, 2]).all()
    assert not (labels.transpose(0, 2, 1)[~masks] != 0).any()
    np.testing.assert_array_equal((labels > 0).any((1, 2)), fields['contains_anomaly'].ravel())
    counts = fields['n_anomalies']
    assert (counts >= 0).all() and (counts <= fields['event_root'].shape[1]).all()
    rows, events = [], []
    cases = range(len(raw))
    if smoke:
        cases = [int(np.argmax(fields['n_channels']))]
    for index in cases:
        mask = masks[index]
        y = labels[index][:, mask]
        p, a, active = score(raw[index][:, mask], verify_public=smoke or index == 0)
        assert p.shape == a.shape == active.shape == y.shape
        is_root = y == 1
        candidates = y != 0
        metrics = {
            'root_cell_vs_rest_AUROC': auc(is_root, p),
            'root_cell_vs_affected_AUROC': auc(is_root[candidates], p[candidates]),
            'anomaly_tick_vs_normal_AUROC': auc(candidates.any(1), a.max(1)),
        }
        from core import any_hit
        if is_root.any():
            for k in (10, 50, 100):
                metrics[f'global_cell_Hit@{k}'] = any_hit(p, is_root, k)
        rows.append(dict(index=index, group=f'events_{counts[index]}', metrics=metrics))
        for event in range(counts[index]):
            root = int(fields['event_root'][index, event])
            start = int(fields['event_start'][index, event])
            length = int(fields['event_length'][index, event])
            assert 0 <= root < len(mask) and mask[root] and 0 <= start < start + length <= len(y)
            channel = int(mask[:root].sum())
            assert is_root[start:start + length, channel].any(), (index, event, root, start, length)
            # The event interval defines the scoring region. This is oracle-window localization.
            values = p[start:start + length].max(0)
            metrics = {f'event_root_channel_Hit@{k}': hit(values, channel, k) for k in KS}
            lag = int(fields['event_max_lag'][index, event])
            events.append(dict(index=index, event=event, root=root, start=start, length=length,
                               group='lagged' if lag > 0 else 'unlagged', lag=lag, metrics=metrics))
        np.savez_compressed(output / f'{index}.npz', native=p, anomaly=a, active=active)
        if index % 50 == 0:
            print('SCORED', index, flush=True)
    # Multiple events from the same recording share a cluster for uncertainty.
    event_summary = summarize(events)
    for group, metrics in event_summary.items():
        chosen = [e for e in events if group == 'all' or e['group'] == group]
        ids = np.array([e['index'] for e in chosen])
        clusters, codes = np.unique(ids, return_inverse=True)
        for key, summary in metrics.items():
            values = np.array([e['metrics'][key] for e in chosen])
            residuals = np.bincount(codes, weights=values - values.mean())
            n_clusters = len(clusters)
            summary['clusters'] = n_clusters
            summary['sem'] = (float(np.sqrt(n_clusters / (n_clusters - 1) * (residuals @ residuals)) / len(values))
                              if n_clusters > 1 else None)
    return dict(cases=rows, events=events, summary=summarize(rows), event_summary=event_summary)


def rcaeval(data, score, output, smoke):
    labels = json.loads((HERE / 'labels.json').read_text())['rcaeval']
    records = [row for row in labels['records'] if row['eligible']]
    assert len(records) == 123
    if smoke:
        records = [max(records, key=lambda row: row['n_timesteps'] * len(row['columns']))]
    import pandas as pd
    rows = []
    for i, row in enumerate(records):
        path = data / (row['case'] + '.parquet')
        assert digest(path) == row['parquet_sha256']
        frame = pd.read_parquet(path)[row['columns']]
        raw = frame.replace([np.inf, -np.inf], np.nan).ffill().fillna(0).to_numpy(dtype=float)
        assert raw.shape == (row['n_timesteps'], len(row['columns']))
        p, a, active = score(raw, verify_public=smoke or i == 0)
        target = output / (row['case'] + '.npz')
        np.savez_compressed(target, native=p, anomaly=a, active=active)
        rows.append(dict(case=row['case'], group=row['fault'], metrics=evaluate(p, a, row),
                         input_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), cache_sha256=digest(target)))
        if i % 25 == 0:
            print('SCORED', i, row['case'], flush=True)
    return dict(cases=rows, summary=summarize(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['Train19', 'V1', 'TimeRCD', 'DADA'])
    parser.add_argument('dataset', choices=['RCAEval', 'PartBench'])
    parser.add_argument('--window', type=int, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--input-sha256')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    import torch
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(72)
    assert digest(args.checkpoint) == args.checkpoint_sha256
    if args.input.is_file():
        assert digest(args.input) == args.input_sha256
    from context import build_score
    score = build_score(args.model, args.checkpoint, args.window)
    args.output.mkdir(parents=True, exist_ok=False)
    worker = rcaeval if args.dataset == 'RCAEval' else partbench
    result = worker(args.input, score, args.output, args.smoke)
    result.update(model=args.model, dataset=args.dataset, context=args.window, smoke=args.smoke,
                  input_sha256=args.input_sha256, checkpoint_sha256=args.checkpoint_sha256,
                  elapsed_seconds=time.monotonic() - start,
                  peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
    (args.output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print('COMPLETE', result['elapsed_seconds'], result['peak_gpu_reserved_bytes'], flush=True)


if __name__ == '__main__':
    main()

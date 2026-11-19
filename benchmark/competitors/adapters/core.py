"""Matched legacy benchmarks for Train19 and a paired DADA feasibility probe."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd

from score import HERE, auc, digest, hit, summarize, train19

REFERENCE = HERE / 'reference'
CONFIG = json.loads((HERE / 'train17_reference_config.json').read_text())
LABELS = json.loads((HERE / 'labels.json').read_text())
DADA_SHA = '66db3cc568d3df550bdb0aab7cf40c191acc1acd4bfee62b2b63af843369d850'


def cats_truth(row):
    columns = CONFIG['cats']['columns']
    truth = np.zeros(row['shape'], dtype=np.int8)
    event_ids = []
    for index, event in enumerate(LABELS['cats_events']):
        start = max(row['start'], event['start'])
        end = min(row['end'], event['end'])
        if start >= end:
            continue
        event_ids.append(index)
        region = slice(start - row['start'], end - row['start'])
        affected = event['affected']
        if isinstance(affected, str):
            affected = ast.literal_eval(affected) if affected.strip().startswith('[') else [affected.strip()]
        for name in affected:
            if name in columns:
                truth[region, columns.index(name)] = 2
        truth[region, columns.index(event['root'])] = 1
    return truth, event_ids


def inputs(task, path):
    reference = json.loads((REFERENCE / f'{task}.json').read_text())
    records = reference['records']
    if task in (0, 1):
        with np.load(path, allow_pickle=False) as z:
            raw, labels, masks = z['x'], z['labels'], z['mask']
        for row in records:
            index = row['index']
            cols = row['channel_indices']
            np.testing.assert_array_equal(np.flatnonzero(masks[index]), cols)
            yield str(index), row, raw[index][:, cols], labels[index][:, cols], [], 'root' if (labels[index] == 1).any() else 'normal'
    elif task in (2, 3):
        assert digest(path) == CONFIG['cats']['data_sha256']
        cols = CONFIG['cats']['columns']
        raw = pd.read_csv(path, usecols=cols, dtype=np.float32)[cols].to_numpy()
        assert raw.shape == (5_000_000, 13) and np.isfinite(raw).all()
        for row in records:
            truth, events = cats_truth(row)
            group = ('calibration' if row['calibration'] else 'normal' if not events else
                     'single' if len(events) == 1 else 'multi')
            yield row['id'], row, raw[row['start']:row['end']], truth, events, group
    else:
        with zipfile.ZipFile(path) as archive:
            for row in records:
                channels, graph, case = row['id'].split('_')
                prefix = f'rca_circa/{channels}/{graph}/cases/{case}/'
                raw = pd.read_csv(io.BytesIO(archive.read(prefix + 'data.csv'))).to_numpy()
                root = int(archive.read(prefix + 'root_cause.txt'))
                onset = int(archive.read(prefix + 'injection_time.txt'))
                assert onset == 3000 and raw.shape == (4000, 50) and 0 <= root < 50
                yield row['id'], row, raw, (root, onset), [graph], 'channel_truth'


def any_hit(values, target, k):
    values, target = values.ravel(), target.ravel()
    n = min(k, len(values))
    cut = np.partition(values, len(values) - n)[len(values) - n]
    above, tied = values > cut, values == cut
    if (above & target).any():
        return 1.0
    candidates, matches = int(tied.sum()), int((tied & target).sum())
    miss = 1.0
    for draw in range(n - int(above.sum())):
        miss *= max(0, candidates - matches - draw) / (candidates - draw)
    return 1 - miss


def metrics(p, a, labels, task):
    if task == 7:
        root, onset = labels
        score = p.max(0)
        target = np.arange(p.shape[1]) == root
        result = {f'channel_Hit@{k}': hit(score, root, k) for k in (1, 5, 10)}
        proxy = np.zeros_like(p, dtype=bool)
        proxy[onset:, root] = True
        for k in (10, 50, 100):
            result[f'proxy_cell_Hit@{k}'] = any_hit(p, proxy, k)
        result['root_channel_vs_rest_AUROC'] = auc(target, score)
        result['post_vs_pre_onset_proxy_AUROC'] = auc(np.arange(len(a)) >= onset, a.max(1))
        return result
    root = labels == 1
    affected = labels == 2
    anomalous = labels > 0
    result = {'anomaly_tick_vs_normal_AUROC': auc(anomalous.any(1), a.max(1))}
    if root.any():
        for k in (1, 5, 10):
            result[f'channel_Hit@{k}'] = any_hit(p.max(0), root.any(0), k)
        for k in (10, 50, 100):
            result[f'global_cell_Hit@{k}'] = any_hit(p, root, k)
        result['root_cell_vs_rest_AUROC'] = auc(root, p)
        result['root_cell_vs_affected_AUROC'] = auc(root[root | affected], p[root | affected])
    return result


def dada_pair(raw):
    import torch
    from DADA.modeling_DADA import DADA, DADAConfig

    source = HERE / 'DADA'
    checkpoint = source / 'pytorch_model.bin'
    assert digest(checkpoint) == DADA_SHA
    config = json.loads((source / 'config.json').read_text())
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = DADA(DADAConfig(**config)).eval()
    model.load_state_dict(state, strict=True)
    extended = DADA(DADAConfig(**{**config, 'seq_len': 2000})).eval()
    state2 = dict(state)
    changed = {key for key, v in extended.state_dict().items() if v.shape != state[key].shape}
    assert changed == {'model.adaptive_bottleneck.w_gate', 'model.adaptive_bottleneck.w_noise'}
    for key in changed:
        state2[key] = state[key].repeat(20, 1) / 20
    extended.load_state_dict(state2, strict=True)
    x = torch.from_numpy(np.ascontiguousarray(raw)).float()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x = x.to(device)
    model, extended = model.to(device), extended.to(device)
    with torch.inference_mode():
        np.random.seed(72)
        torch.manual_seed(72)
        stitched = model.infer(x.reshape(20, 100, 13), norm=1).reshape(1, 2000)
        np.random.seed(72)
        torch.manual_seed(72)
        try:
            model.infer(x[None], norm=1)
        except IndexError as error:
            released_error = str(error)
        else:
            raise AssertionError('Released model unexpectedly accepted 2000 ticks')
        np.random.seed(72)
        torch.manual_seed(72)
        adapted = extended.infer(x[None], norm=1)
    assert stitched.shape == adapted.shape == (1, 2000)
    assert torch.isfinite(stitched).all() and torch.isfinite(adapted).all()
    return stitched.cpu().numpy().ravel(), adapted.cpu().numpy().ravel(), released_error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['0', '1', '2', '3', '7', 'dada'])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--input-sha256', required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--window', type=int, choices=(100, 2000, 5000))
    parser.add_argument('--model', choices=('Train19', 'V1', 'TimeRCD'), default='Train19')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    assert digest(args.input) == args.input_sha256
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if args.task == 'dada':
        rows = []
        for name, row, raw, truth, ids, group in inputs(2, args.input):
            if group != 'single':
                continue
            stitched, adapted, error = dada_pair(raw)
            target = (truth > 0).any(1)
            np.savez_compressed(args.output / f'{name}.npz', stitched=stitched, adapted=adapted, target=target)
            rows.append(dict(case=name, event=ids[0], group=group, metrics=dict(
                raw100_stitched_tick_AUROC=auc(target, stitched),
                experimental2000_tick_AUROC=auc(target, adapted))))
            if len(rows) == 1:
                break
        assert rows
        result = dict(cases=rows, summary=summarize(rows), released_error=error, feasibility_only=True)
    else:
        assert torch.cuda.is_available() and digest(args.checkpoint) == args.checkpoint_sha256
        task = int(args.task)
        window = args.window or (2000 if task == 2 else 5000)
        from context import build_score
        score = build_score(args.model, args.checkpoint, window)
        rows = []
        for index, (name, row, raw, truth, ids, group) in enumerate(inputs(task, args.input)):
            xhash = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            assert list(raw.shape) == row['shape'] and xhash == row['input_sha256'], name
            p, a, active = score(raw, verify_public=index == 0)
            cache = args.output / f'{name}.npz'
            np.savez_compressed(cache, native=p, anomaly=a, active=active)
            rows.append(dict(case=name, group=group, cluster_ids=ids, input_sha256=xhash, cache_sha256=digest(cache),
                             metrics=metrics(p, a, truth, task) if group != 'calibration' else {}))
            if index % 50 == 0:
                print('SCORED', index, name, flush=True)
            if args.smoke:
                break
        report = summarize(rows)
        for group in ('single', 'channel_truth'):
            if group not in report:
                continue
            for key, item in report[group].items():
                valid = [row for row in rows if row['group'] == group and row['metrics'].get(key) is not None]
                cluster, codes = np.unique([row['cluster_ids'][0] for row in valid], return_inverse=True)
                residual = np.bincount(codes, weights=[row['metrics'][key] - item['mean'] for row in valid])
                n = len(cluster)
                item['clusters'] = n
                item['sem'] = float(np.sqrt(n / (n - 1) * (residual @ residual)) / len(valid)) if n > 1 else None
        result = dict(task=task, model=args.model, context=window, cases=rows, summary=report, smoke=args.smoke,
                      peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
    result.update(input_sha256=args.input_sha256, checkpoint_sha256=args.checkpoint_sha256,
                  elapsed_seconds=time.monotonic() - started)
    (args.output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print('COMPLETE', result['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    main()

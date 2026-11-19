"""Matched RCAEval 100-tick context ablation on the frozen 123 recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

BASE = Path(__file__).resolve().parent
WEIGHTS = {
    'V1': ('v1.pt', '9c941ce011198792c57c00cfd80a5bc32fe9f75d25a39c7df88adc1fe7ab2c0f'),
    'TimeRCD': ('timercd.pth', 'a497ac910f24f8fb347d690a21b60d74bc04785ebc777880553c158dea4434d0'),
}
CONTEXT = 100


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def stage(root, records, revision):
    assert len(records) == 123
    root.mkdir(parents=True, exist_ok=True)

    def fetch(row):
        target = root / (row['case'] + '.parquet')
        expected = row['parquet_sha256']
        if target.exists():
            assert digest(target) == expected, target
            return
        url = f'https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/{revision}/{row["case"]}/metrics.parquet'
        with urlopen(url, timeout=60) as response:
            data = response.read()
        assert hashlib.sha256(data).hexdigest() == expected, target
        temp = target.with_suffix('.partial')
        temp.write_bytes(data)
        temp.replace(target)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, records))
    print('STAGED 123 HASH-VERIFIED RECORDINGS', flush=True)


def scorer(name, checkpoint):
    import numpy as np
    import torch
    if name == 'V1':
        sys.path.insert(0, str(BASE / 'v1'))
        from simon_five_cache import native_definitions
        ns = native_definitions(BASE / 'v1/run_new.py')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = ns['TimeSeriesPretrainModel'](ns['config'], num_classes=3)
        model.load_state_dict(state['model_state_dict'], strict=True)
        model.cuda().eval()
        del state
        ns['WINDOW'] = ns['MAX_STEPS_PER_BATCH'] = CONTEXT

        def score(raw):
            logits = []

            def capture(_module, _inputs, output):
                assert output.shape[1:] == (CONTEXT, 75, 3)
                logits.append(torch.softmax(output, -1).cpu().numpy())

            hook = model.anomaly_head.register_forward_hook(capture)
            try:
                tick = ns['run_mine'](model, raw)
            finally:
                hook.remove()
            p = np.concatenate(logits).reshape(-1, 75, 3)[:len(raw), :raw.shape[1]]
            np.testing.assert_allclose((1 - p[..., 0]).max(1), tick, atol=2e-6, rtol=2e-5)
            return p[..., 1], p[..., 1] + p[..., 2]
    else:
        sys.path.insert(0, str(BASE / 'timercd'))
        from time_rcd import TimeRCDDetector
        model = TimeRCDDetector.from_local(checkpoint, variant='multi', win_size=CONTEXT,
                                            batch_size=1, device='cuda')

        def score(raw):
            model._ensure_tester(raw.shape[1])
            probabilities = []
            pooled = []

            def capture(_module, _inputs, output):
                assert output.shape[1:] == (min(CONTEXT, len(raw)), raw.shape[1], 2)
                probabilities.append(torch.softmax(output, -1)[..., 1].cpu().numpy())
                pooled.append(torch.softmax(output.mean(dim=-2), -1)[..., 1].cpu().numpy())

            hook = model._tester.model.anomaly_head.register_forward_hook(capture)
            try:
                tick = model.predict(raw)
            finally:
                hook.remove()
            np.testing.assert_array_equal(np.concatenate(pooled).ravel()[:len(raw)], tick)
            p = np.concatenate(probabilities).reshape(-1, raw.shape[1])[:len(raw)]
            return p, p
    return score


def evaluate(native, anomaly, row):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    # Fractional credit when an exact tie crosses the top-K boundary.
    def hit(values, positive, k):
        order = np.partition(values, max(0, values.size - k))
        cutoff = order[max(0, values.size - k)]
        above, tied = values > cutoff, values == cutoff
        if np.any(positive & above):
            return 1.0
        candidates, matches = int(tied.sum()), int((positive & tied).sum())
        draws = min(k, values.size) - int(above.sum())
        miss = 1.0
        for i in range(draws):
            miss *= max(0, candidates - matches - i) / (candidates - i)
        return 1 - miss

    names = np.array([column.rsplit('_', 1)[0] for column in row['columns']])
    units = np.array(row['services'])
    unit_scores = np.array([native[:, names == unit].max() for unit in units])
    unit_root = units == row['root_cause_service']
    indicator = row['columns'].index(row['indicator_channel'])
    cell_root = np.zeros(native.shape, dtype=bool)
    cell_root[row['normal_ticks']:, indicator] = True
    result = {f'unit_Hit@{k}': hit(unit_scores, unit_root, k) for k in (1, 5, 10)}
    result.update({f'proxy_cell_Hit@{k}': hit(native.ravel(), cell_root.ravel(), k)
                   for k in (10, 50, 100)})
    result['unit_root_vs_rest_AUROC'] = float(roc_auc_score(unit_root, unit_scores))
    result['proxy_post_vs_pre_AUROC'] = float(roc_auc_score(
        np.arange(len(native)) >= row['normal_ticks'], anomaly.max(axis=1)))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['stage', 'V1', 'TimeRCD'])
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    labels = json.loads((BASE / 'labels.json').read_text())['rcaeval']
    records = [row for row in labels['records'] if row['eligible']]
    if args.mode == 'stage':
        stage(args.inputs, records, labels['revision'])
        return

    import numpy as np
    import pandas as pd
    import torch
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(72)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    filename, expected = WEIGHTS[args.mode]
    checkpoint = args.weights / filename
    assert digest(checkpoint) == expected
    assert len(records) == 123
    for row in records:
        assert digest(args.inputs / (row['case'] + '.parquet')) == row['parquet_sha256']
    score = scorer(args.mode, checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for index, row in enumerate(records):
        frame = pd.read_parquet(args.inputs / (row['case'] + '.parquet'))
        raw = frame[row['columns']].replace([np.inf, -np.inf], np.nan).ffill().fillna(0).to_numpy(dtype=float)
        assert raw.shape == (row['n_timesteps'], len(row['columns']))
        native, anomaly = score(raw)
        assert native.shape == anomaly.shape == raw.shape
        assert np.isfinite(native).all() and np.isfinite(anomaly).all()
        assert ((native >= 0) & (native <= anomaly + 2e-6) & (anomaly <= 1 + 2e-6)).all()
        path = args.output / (row['case'] + '.npz')
        np.savez_compressed(path, native=native, anomaly=anomaly)
        results.append(dict(case=row['case'], fault=row['fault'], cache_sha256=digest(path),
                            input_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                            metrics=evaluate(native, anomaly, row)))
        print('SCORED', index + 1, row['case'], flush=True)
    means = {metric: float(np.mean([row['metrics'][metric] for row in results]))
             for metric in results[0]['metrics']}
    (args.output / 'results.json').write_text(json.dumps(dict(
        model=args.mode, context=CONTEXT, checkpoint_sha256=expected, torch_version=torch.__version__,
        labels_sha256=digest(BASE / 'labels.json'), mean=means, cases=results), indent=2))


if __name__ == '__main__':
    main()

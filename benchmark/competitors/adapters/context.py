"""Select the existing model adapters for a controlled window comparison."""
import json

import numpy as np

import run
from score import HERE, train19


def build_score(model, checkpoint, window):
    if model == 'Train19':
        return train19(checkpoint, window)
    if model == 'DADA':
        assert window == 100, 'The released DADA checkpoint requires 100 ticks'
        return dada_raw(checkpoint)

    run.CONTEXT = window
    native_score = run.scorer(model, checkpoint)

    def score(raw, verify_public=False):
        root, anomaly = native_score(raw)
        assert root.shape == anomaly.shape == raw.shape
        assert np.isfinite(root).all() and np.isfinite(anomaly).all()
        return root, anomaly, np.ones(raw.shape, dtype=bool)

    return score


def dada_raw(checkpoint):
    import torch
    from DADA.modeling_DADA import DADA, DADAConfig

    config = json.loads((HERE / 'DADA/config.json').read_text())
    model = DADA(DADAConfig(**config)).cuda().eval()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    np.random.seed(72)

    @torch.inference_mode()
    def score(raw, verify_public=False):
        values = np.asarray(raw, dtype=np.float32)
        padded = np.pad(values, ((0, (-len(values)) % 100), (0, 0)), mode='edge')
        windows = torch.from_numpy(padded.reshape(-1, 100, raw.shape[1])).cuda()
        reconstruction = model.model.infer(windows, norm=1)
        cell = reconstruction.var(dim=0)
        if verify_public:
            rng = np.random.get_state()
            np.random.seed(72)
            check = model.model.infer(windows, norm=1).var(dim=0).mean(-1)
            np.random.seed(72)
            public = model.infer(windows, norm=1)
            np.random.set_state(rng)
            torch.testing.assert_close(check, public)
        scores = cell.reshape(padded.shape)[:len(values)].cpu().numpy()
        assert scores.shape == values.shape and np.isfinite(scores).all()
        return scores, scores, np.ones(scores.shape, dtype=bool)

    return score

"""Exercise every policy update on tiny random CPU features. No benchmark scores."""
import tempfile
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .credit import METHODS, train_rl
from .environment import verify_item
from .policy import ActionHead, Batch, Features, step_supervision, supervise
from .tasks import prompts, task_stream
from .train import evaluate


def tiny(count=32):
    items, cache = [], {}
    for t in islice(task_stream(), count):
        ids = [cache.setdefault(s, len(cache)) for s in prompts(t)]
        items.append(dict(t, **verify_item(t), ids=ids))
    generator = torch.Generator().manual_seed(17)
    h = torch.randn((len(cache), 64), generator=generator)
    w = torch.randn((8, 64), generator=generator) / 8
    return Features(h, h @ w.T), Batch.pack(items)


def smoke():
    torch.set_num_threads(2)
    features, data = tiny()
    model = ActionHead(features, seed=101)
    initial = model.A.detach().clone()
    sft = supervise(model, data, 101)
    assert sft['updates'] > 0 and not torch.equal(model.A.detach(), initial)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        model.save(path / 'start.pt')
        for method in METHODS:
            model.restore(path / 'start.pt')
            out = train_rl(model, data, 101, method, path / 'trace.npz')
            assert out['retained'] == 8 * len(data)
            assert np.isfinite(out['logs']).all()
            with np.load(path / 'trace.npz') as records:
                assert records['actions'].shape == (len(data), 8, 16)
                assert np.all(records['advantage'][records['actions'] == -1] == 0)
        step_supervision(model, data, 101)
        assert evaluate(model, data)[0]['n'] == len(data)
    print('CPU smoke passed • random 64-dimensional features • 32 tasks • 5 RL updates tested')


if __name__ == '__main__':
    smoke()

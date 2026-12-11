import numpy as np

from namp import model as M
from namp.train import Sampler


def _x():
    rng = np.random.default_rng(0)
    n = M.V3_TRAIN_START + 48_000 * 60 + M.V3_VALIDATE_LEN
    x = (rng.standard_normal(n) * 0.01).astype(np.float32)
    x[M.V3_TRAIN_START + 48_000 * 50 : M.V3_TRAIN_START + 48_000 * 55] *= 30  # one loud stretch
    return x


def test_loud_excerpts_include_the_loudest_part():
    x = _x()
    ys = [x.copy()]
    even = Sampler(x, ys, np.zeros((1, 0), np.float32), 100, 2048, 0, train_seconds=10, chunk_seconds=2.5)
    loud = Sampler(x, ys, np.zeros((1, 0), np.float32), 100, 2048, 0, train_seconds=10, chunk_seconds=2.5,
                   excerpts="loud")
    def peak(s):
        return max(np.sqrt(np.mean(x[a : a + 120_000] ** 2)) for a, _ in s.chunks)
    assert len(loud.chunks) == len(even.chunks) == 4
    assert peak(loud) > 5 * peak(even)


def test_per_setting_inputs():
    x = _x()
    hot = np.clip(x * 3, -1, 1)
    ys = [x * 0.5, hot * 0.5]
    s = Sampler([x, hot], ys, np.array([[0.0], [1.0]], np.float32), 100, 2048, 0)
    xa, _, ya, idx = s.batch(16)
    for xi, yi, i in zip(xa, ya, idx):
        assert np.allclose(yi, 0.5 * xi[99:]), i  # each target is aligned with its own input

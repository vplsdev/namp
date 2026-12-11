"""Library API (namp.api): in-memory training with the frozen capture preset, and evaluation.

The synthetic input has the real v3 signal's length (9,120,000 samples at 48 kHz) so the
training region, the 20 s excerpt layout and the held-out tail match a real capture.
The "pedal" is a tanh drive whose gain knob maps 0..1 to 1..20x.
"""

from __future__ import annotations

import numpy as np
import pytest

from namp import api
from namp import model as M

V3_LEN = 9_120_000


def pedal(x: np.ndarray, gain: float) -> np.ndarray:
    return (0.5 * np.tanh((1.0 + 19.0 * gain) * x)).astype(np.float32)


@pytest.fixture(scope="module")
def signal():
    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(V3_LEN)).astype(np.float32)
    takes = [(pedal(x, g), [g]) for g in (0.2, 0.8)]
    return x, takes


def test_preset_step_rule():
    p = api.PRESETS["capture-v1"]
    assert p == {"arch": "knob", "channels": 8, "out_gain": True, "loss": "esr", "train_seconds": 20.0,
                 "steps_small": 6000, "steps_large": 24000, "small_max_settings": 150}
    assert api.preset_steps(120) == 6000
    assert api.preset_steps(150) == 6000
    assert api.preset_steps(480) == 24000


def test_software_preset_trains_on_the_whole_signal():
    p = api.PRESETS["capture-software"]
    assert p["train_seconds"] == 0.0
    assert (p["steps_small"], p["steps_large"]) == (24000, 48000)
    assert api.preset_steps(60, "capture-software") == 24000


def test_train_model_tiny_runs_and_resumes(signal, tmp_path):
    x, takes = signal
    out = tmp_path / "model.pt"
    seen = []

    def on_progress(p):
        assert set(p) == {"step", "steps", "val_esr", "eta_s"}
        seen.append(p)

    stop_after_2 = lambda: bool(seen) and seen[-1]["step"] == 2  # noqa: E731
    r = api.train_model(takes, x, out, steps=4, on_progress=on_progress,
                        checkpoint=True, should_stop=stop_after_2)
    assert r == out
    assert [p["step"] for p in seen] == [1, 2]
    assert out.with_suffix(".ckpt.pt").exists()

    seen.clear()
    r = api.train_model(takes, x, out, steps=4, on_progress=on_progress, checkpoint=True)
    assert [p["step"] for p in seen] == [3, 4]
    assert all(p["steps"] == 4 for p in seen)
    assert seen[-1]["val_esr"] is not None and np.isfinite(seen[-1]["val_esr"])
    assert not out.with_suffix(".ckpt.pt").exists()

    net, meta = M.load(r, "cpu")
    assert meta["step"] == 4
    assert meta["preset"] == "capture-v1"
    y = M.predict(net, x[-48_000:], [0.5], "cpu")
    assert y.shape == (48_000,) and np.all(np.isfinite(y))


def test_val_every_checkpoints_mid_run(signal, tmp_path):
    """With val_every=2 a checkpoint exists after step 2 even though training is not stopped."""
    import torch

    x, takes = signal
    out = tmp_path / "model.pt"
    ckpts = []

    def on_progress(p):
        ck = out.with_suffix(".ckpt.pt")
        ckpts.append(torch.load(ck, map_location="cpu", weights_only=False)["step"] if ck.exists() else None)
        if p["step"] >= 2:
            assert p["val_esr"] is not None

    api.train_model(takes, x, out, steps=4, on_progress=on_progress, val_every=2)
    assert ckpts == [None, 2, 2, 2]
    assert not out.with_suffix(".ckpt.pt").exists()


def test_evaluate_reports_esr_and_spec_db(signal, tmp_path):
    x, takes = signal
    out = api.train_model(takes, x, tmp_path / "m.pt", steps=1, checkpoint=False)
    rows = api.evaluate(out, takes, x)
    assert len(rows) == 2
    for row, (_, knobs) in zip(rows, takes):
        assert set(row) == {"knobs", "esr", "spec_db"}
        assert row["knobs"] == knobs
        assert np.isfinite(row["esr"]) and row["esr"] >= 0
        assert row["spec_db"] >= 0


def test_train_model_is_silent(signal, tmp_path, capsys):
    x, takes = signal
    api.train_model(takes, x, tmp_path / "quiet.pt", steps=1, checkpoint=False)
    assert capsys.readouterr().out == ""


def test_low_disk_raises_instead_of_exiting(signal, tmp_path, monkeypatch):
    import namp.train as T

    x, takes = signal
    monkeypatch.setattr(T, "MIN_FREE_GB", 1e12)
    with pytest.raises(api.LowDiskSpaceError):
        try:
            api.train_model(takes, x, tmp_path / "m.pt", steps=2)
        except SystemExit:  # pragma: no cover - the bug this guards against
            pytest.fail("train_model raised SystemExit")


def test_low_disk_during_training_saves_checkpoint_first(signal, tmp_path, monkeypatch):
    import namp.train as T

    x, takes = signal
    calls = []

    def disk():
        calls.append(1)
        if len(calls) > 1:  # fine at start, full at the first validation
            raise T.LowDiskSpaceError("full")

    monkeypatch.setattr(T, "check_system_disk", disk)
    ys = [y for y, _ in takes]
    knobs = np.array([k for _, k in takes], dtype=np.float32)
    out = tmp_path / "m.pt"
    args = T.default_args(out=out, arch="knob", out_gain=True, loss="esr", train_seconds=20.0, steps=4,
                          val_every=2, checkpoint=True, device=T.default_device())
    with pytest.raises(T.LowDiskSpaceError):
        T._train(args, x, 48_000, ys, knobs, {"target": None, "knobs": ["g"], "renders": [], "snapshot": None})
    import torch

    assert torch.load(out.with_suffix(".ckpt.pt"), weights_only=False)["step"] == 2


def test_float16_takes_stay_float16(signal, tmp_path):
    signal = signal[0]
    # Hundreds of full-length takes must not be widened to float32 in RAM (506 takes = 18.5 GB).
    np.save(tmp_path / "t.npy", (0.5 * signal).astype(np.float16))
    y = np.load(tmp_path / "t.npy", mmap_mode="r")
    ys, _ = api._check_takes([(y, [0.5])], signal)
    assert ys[0].dtype == np.float16 and isinstance(ys[0], np.memmap)
    ys, _ = api._check_takes([([0.0] * len(signal), [0.5])], signal)
    assert ys[0].dtype == np.float32


def test_train_model_channels_and_switch_bases(signal, tmp_path):
    x, _ = signal
    takes = [(pedal(x, g) * (1 - 2 * s), [g, s]) for g in (0.2, 0.8) for s in (0.0, 1.0)]
    out = api.train_model(takes, x, tmp_path / "m.pt", steps=2, checkpoint=False, channels=12, switch_bases=[1])
    net, _ = M.load(out, "cpu")
    assert net.channels == 12 and net.switch_idx == [1] and len(net.extra_bases) == 1
    with pytest.raises(ValueError, match="out of range"):
        api.train_model(takes, x, tmp_path / "n.pt", steps=1, checkpoint=False, switch_bases=[2])


def test_train_model_mix(signal, tmp_path):
    x, takes = signal
    out = api.train_model(takes, x, tmp_path / "m.pt", steps=2, checkpoint=False, mix=4)
    net, _ = M.load(out, "cpu")
    assert net.mix == 4

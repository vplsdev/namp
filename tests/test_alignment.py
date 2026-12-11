"""Training windows and chunked inference must line up output[i] with audio[i]."""

import numpy as np
import torch

from namp import model as M
from namp.train import Sampler


def test_sampler_target_is_aligned_with_last_input_sample():
    n = M.V3_TRAIN_START + M.V3_VALIDATE_LEN + 50_000
    x = np.arange(n, dtype=np.float32)
    ys = x[None].copy()  # identity "plugin"
    s = Sampler(x, ys, np.zeros((1, 0), np.float32), rf=100, seg=1000, seed=0)
    xa, _, ya, _ = s.batch(4)
    # target window = the last `seg` input samples of each window
    np.testing.assert_array_equal(ya, xa[:, 99:])
    assert xa.min() >= M.V3_TRAIN_START
    assert xa.max() < n - M.V3_VALIDATE_LEN


def test_predict_chunking_matches_single_pass():
    torch.manual_seed(0)
    net, _ = M.build(n_knobs=2, channels=3)
    net.eval()
    audio = np.random.default_rng(0).standard_normal(5000).astype(np.float32) * 0.1
    knobs = [0.2, 0.9]
    full = M.predict(net, audio, knobs, "cpu", chunk=10_000)
    chunked = M.predict(net, audio, knobs, "cpu", chunk=777)
    assert full.shape == audio.shape
    np.testing.assert_allclose(full, chunked, atol=1e-5)


def test_film_starts_as_identity_of_plain_model():
    """With identity-initialized FiLM, outputs equal the same weights without FiLM."""
    torch.manual_seed(0)
    plain, _ = M.build(n_knobs=2, channels=3)
    torch.manual_seed(0)
    film, _ = M.build(n_knobs=2, channels=3, film=["activation_pre_film"])
    film.load_state_dict(plain.state_dict(), strict=False)
    audio = np.random.default_rng(2).standard_normal(4000).astype(np.float32) * 0.1
    np.testing.assert_allclose(M.predict(plain, audio, [0.3, 0.7], "cpu"),
                               M.predict(film, audio, [0.3, 0.7], "cpu"), atol=1e-6)


def test_film_model_round_trips_through_save_load(tmp_path):
    net, cfg = M.build(n_knobs=1, channels=3, film=["activation_pre_film"])
    M.save(tmp_path / "m.pt", net, cfg, {"x": 1})
    net2, meta = M.load(tmp_path / "m.pt", "cpu")
    audio = np.random.default_rng(3).standard_normal(3000).astype(np.float32) * 0.1
    np.testing.assert_allclose(M.predict(net.eval(), audio, [0.5], "cpu"), M.predict(net2, audio, [0.5], "cpu"))


def test_knobs_change_output():
    torch.manual_seed(0)
    net, _ = M.build(n_knobs=1, channels=3)
    audio = np.random.default_rng(1).standard_normal(3000).astype(np.float32) * 0.1
    a = M.predict(net, audio, [0.0], "cpu")
    b = M.predict(net, audio, [1.0], "cpu")
    assert not np.allclose(a, b)


def test_knob_a2_bake_matches_conditioned_model():
    """Baked plain-A2 weights must reproduce the knob-conditioned model exactly."""
    from namp.knobnet import KnobA2

    torch.manual_seed(0)
    for channels, out_gain in ((3, False), (8, False), (3, True), (8, True)):
        net = KnobA2(n_knobs=3, channels=channels, hidden=16, out_gain=out_gain)
        with torch.no_grad():  # make the knob network non-trivial
            for p in net.mlp.parameters():
                p.normal_(0, 0.3)
        audio = np.random.default_rng(4).standard_normal(20000).astype(np.float32) * 0.2
        for knobs in ([0.1, 0.9, 0.4], [1.0, 0.0, 0.5]):
            conditioned = M.predict(net.eval(), audio, knobs, "cpu")
            baked = M.predict(net.bake(knobs), audio, [], "cpu")
            assert np.abs(conditioned).max() > 1e-4
            np.testing.assert_allclose(baked, conditioned, rtol=1e-4, atol=1e-6)


def test_knob_a2_starts_as_base_network():
    from namp.knobnet import KnobA2

    net = KnobA2(n_knobs=2, channels=3, hidden=8).eval()
    audio = np.random.default_rng(5).standard_normal(8000).astype(np.float32) * 0.2
    np.testing.assert_allclose(M.predict(net, audio, [0.3, 0.8], "cpu"), M.predict(net.base, audio, [], "cpu"),
                               atol=1e-6)


def test_namp_flat_bake_matches_torch_bake(tmp_path):
    """The reference flat-stream folding (what C++ players implement) equals KnobA2.bake(), A2 Lite and Full."""
    import json as _json

    from nam.models.wavenet import WaveNet as _W

    import namp
    from namp.export import export_v1
    from namp.knobnet import KnobA2

    torch.manual_seed(1)
    controls = [{"id": k, "name": k.capitalize(), "type": "knob", "default": 0.5} for k in ("gain", "bass", "treble")]
    for channels, out_gain in ((3, False), (8, False), (3, True), (8, True)):
        net = KnobA2(n_knobs=3, channels=channels, hidden=16, out_gain=out_gain)
        with torch.no_grad():
            for p in net.mlp.parameters():
                p.normal_(0, 0.3)
        path = tmp_path / f"m{channels}{out_gain}.namp"
        doc = export_v1(controls, [{"when": {}, "inputs": ["gain", "bass", "treble"], "net": net}], path)
        cond = doc["metadata"]["parametric"]["variants"][0]["conditioning"]
        layout = namp.a2_layout(doc["config"])
        # top-level weights = baked at defaults
        np.testing.assert_allclose(doc["weights"], _W(net.bake([0.5] * 3))._export_weights(), atol=1e-6)
        for knobs in ([0.0, 1.0, 0.3], [1.0, 0.2, 0.9]):
            flat = namp.bake_flat(np.array(cond["base_weights"]), layout, cond["mlp"], knobs)
            ref = _W(net.bake(knobs))._export_weights()
            np.testing.assert_allclose(flat, ref, rtol=1e-5, atol=1e-6)
        assert _json.loads(path.read_text())["config"].get("in_channels", 1) == 1


def test_knob_a2_switch_bases_bake_matches_conditioned_model():
    """Each switch combination uses its own base weights; baking picks the matching base."""
    from namp.knobnet import KnobA2

    torch.manual_seed(2)
    net = KnobA2(n_knobs=4, channels=3, hidden=16, out_gain=True, switch_bases=[2, 3])
    with torch.no_grad():
        for p in net.parameters():  # make the knob network and every base distinct
            p.add_(torch.randn_like(p) * 0.05)
    audio = np.random.default_rng(6).standard_normal(16000).astype(np.float32) * 0.2
    outs = []
    for knobs in ([0.3, 0.6, 0.0, 0.0], [0.3, 0.6, 1.0, 0.0], [0.3, 0.6, 0.0, 1.0], [0.3, 0.6, 1.0, 1.0]):
        conditioned = M.predict(net.eval(), audio, knobs, "cpu")
        np.testing.assert_allclose(M.predict(net.bake(knobs), audio, [], "cpu"), conditioned, rtol=1e-4, atol=1e-6)
        outs.append(conditioned)
    assert not np.allclose(outs[0], outs[3])
    # a mixed batch routes each item through its own base
    knobs = torch.tensor([[0.3, 0.6, 0.0, 0.0], [0.3, 0.6, 1.0, 1.0]])
    xin = M.with_knobs(torch.from_numpy(np.stack([audio[:9000]] * 2)), knobs)
    with torch.no_grad():
        y = net(xin)[:, 0].numpy()
    for row, knobs in ((0, [0.3, 0.6, 0.0, 0.0]), (1, [0.3, 0.6, 1.0, 1.0])):
        ref = M.predict(net, audio[:9000], knobs, "cpu")
        np.testing.assert_allclose(y[row], ref[-y.shape[1]:], rtol=1e-4, atol=1e-6)


def test_sampler_short_signal_stays_in_excerpts():
    """--train-seconds: every training window lies inside one of the fixed excerpts."""
    from namp.train import Sampler

    x = np.zeros(190 * 48_000, dtype=np.float32)
    ys = [x.copy()]
    s = Sampler(x, ys, np.zeros((1, 0), np.float32), rf=6347, seg=32_768, seed=0, train_seconds=20, chunk_seconds=2.5)
    assert len(s.chunks) == 8
    n = 32_768 + 6347 - 1
    clen = int(2.5 * 48_000)
    for _ in range(50):
        xa, _, _, _ = s.batch(4)
    starts = [s.rng.integers(a, b + 1) for a, b in s.chunks]
    for (a, b), st in zip(s.chunks, starts):
        assert a <= st <= b and st + n <= a + clen
    assert s.chunks[-1][0] + clen <= len(x) - M.V3_VALIDATE_LEN


def test_sampler_rotation_covers_signal():
    """--rotate: each setting keeps k excerpts, but different settings use different excerpts."""
    from namp.train import Sampler

    x = np.zeros(190 * 48_000, dtype=np.float32)
    ys = [x] * 40
    s = Sampler(x, ys, np.zeros((40, 0), np.float32), rf=6347, seg=32_768, seed=0, train_seconds=20, rotate=True)
    assert all(len(c) == 8 for c in s.per_setting)
    used = {a for c in s.per_setting for a, _ in c}
    assert len(used) > 3 * 8  # many more distinct excerpts overall than any one setting sees
    s.batch(16)


def test_namp_v1_variants_bake(tmp_path):
    """.namp 1.0: each switch position uses its own variant; reference bake equals the torch
    bake; top-level weights are the default variant at default knobs."""
    from nam.models.wavenet import WaveNet as _W

    import namp
    from namp.export import export_v1
    from namp.knobnet import KnobA2

    torch.manual_seed(3)
    nets = []
    for _ in range(2):
        net = KnobA2(n_knobs=2, channels=3, hidden=16, out_gain=True)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        nets.append(net.eval())
    controls = [
        {"id": "gain", "name": "Gain", "type": "knob", "default": 0.4},
        {"id": "tone", "name": "Tone", "type": "knob", "default": 0.6},
        {"id": "bright", "name": "Bright", "type": "switch", "default": 0},
    ]
    variants = [{"when": {"bright": 0}, "inputs": ["gain", "tone"], "net": nets[0]},
                {"when": {"bright": 1}, "inputs": ["gain", "tone"], "net": nets[1]}]
    doc = export_v1(controls, variants, tmp_path / "v1.namp",
                         user_metadata={"name": "Test", "gear_type": "amp", "input_level_dbu": 12.0})
    assert doc["metadata"]["parametric"]["format_version"] == "1.0.0"
    assert doc["metadata"]["name"] == "Test" and doc["metadata"]["input_level_dbu"] == 12.0
    np.testing.assert_allclose(doc["weights"], _W(nets[0].bake([0.4, 0.6]))._export_weights(), atol=1e-6)
    for bright, net in ((0, nets[0]), (1, nets[1])):
        flat = namp.bake_doc(doc, {"gain": 0.9, "tone": 0.1, "bright": bright})
        np.testing.assert_allclose(flat, _W(net.bake([0.9, 0.1]))._export_weights(), rtol=1e-5, atol=1e-6)
    # switch-base model expands into one variant per base
    sb = KnobA2(n_knobs=3, channels=3, hidden=16, out_gain=True, switch_bases=[2])
    with torch.no_grad():
        for p in sb.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    doc2 = export_v1(controls, [{"inputs": ["gain", "tone", "bright"], "net": sb.eval()}], tmp_path / "sb.namp")
    assert len(doc2["metadata"]["parametric"]["variants"]) == 2
    for bright in (0, 1):
        np.testing.assert_allclose(namp.bake_doc(doc2, {"gain": 0.2, "tone": 0.7, "bright": bright}),
                                   _W(sb.bake([0.2, 0.7, float(bright)]))._export_weights(), rtol=1e-5, atol=1e-6)


def test_knob_a2_mix_starts_as_film_model_and_bakes_exactly(tmp_path):
    """Weight mixing: fresh = FiLM-only output; with trained change sets, bake reproduces the
    conditioned model, a mixed batch matches single items, and save/load keeps it."""
    from namp.knobnet import KnobA2

    torch.manual_seed(3)
    net = KnobA2(n_knobs=3, channels=3, hidden=16, out_gain=True, mix=4)
    audio = np.random.default_rng(7).standard_normal(16000).astype(np.float32) * 0.2
    np.testing.assert_allclose(M.predict(net.eval(), audio, [0.2, 0.5, 0.9], "cpu"),
                               M.predict(net.base, audio, [], "cpu"), atol=1e-6)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    outs = []
    for knobs in ([0.1, 0.9, 0.4], [1.0, 0.0, 0.5]):
        conditioned = M.predict(net.eval(), audio, knobs, "cpu")
        np.testing.assert_allclose(M.predict(net.bake(knobs), audio, [], "cpu"), conditioned, rtol=1e-4, atol=1e-6)
        outs.append(conditioned)
    assert not np.allclose(outs[0], outs[1])
    xin = M.with_knobs(torch.from_numpy(np.stack([audio[:9000]] * 2)), torch.tensor([[0.1, 0.9, 0.4], [1.0, 0.0, 0.5]]))
    with torch.no_grad():
        y = net(xin)[:, 0].numpy()
    for row, knobs in ((0, [0.1, 0.9, 0.4]), (1, [1.0, 0.0, 0.5])):
        ref = M.predict(net, audio[:9000], knobs, "cpu")[-y.shape[1]:]
        np.testing.assert_allclose(y[row], ref, rtol=1e-4, atol=1e-6)
    cfg = {"arch": "knob", "n_knobs": 3, "channels": 3, "hidden": 16, "out_gain": True, "mix": 4}
    M.save(tmp_path / "m.pt", net, cfg, {})
    net2, _ = M.load(tmp_path / "m.pt", "cpu")
    np.testing.assert_allclose(M.predict(net2, audio, [0.1, 0.9, 0.4], "cpu"), outs[0], rtol=1e-5, atol=1e-7)

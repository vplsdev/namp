"""namp (the format reference): conformance vectors, validation, the 1.1 mix path, to_nam, the CLI."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from nam.models import init_from_nam
from nam.models.wavenet import WaveNet as _W

import namp
from namp import cli
from namp.export import export_v1, level_metadata
from namp.knobnet import KnobA2

VEC = Path(__file__).parent / "vectors"
EXPECTED = json.loads((VEC / "expected.json").read_text())


def _net(seed: int, n_knobs: int, **kw) -> KnobA2:
    torch.manual_seed(seed)
    net = KnobA2(n_knobs=n_knobs, channels=3, hidden=16, out_gain=True, **kw)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net.eval()


KNOBS = [{"id": "gain", "name": "Gain", "type": "knob", "default": 0.4},
         {"id": "tone", "name": "Tone", "type": "knob", "default": 0.6}]


@pytest.mark.parametrize("name", sorted(EXPECTED["cases"]))
def test_conformance_vectors(name):
    doc = namp.read(VEC / name)
    for case in EXPECTED["cases"][name]:
        np.testing.assert_allclose(namp.bake_doc(doc, case["settings"]), case["weights"], atol=EXPECTED["tolerance"])
    # top-level weights = the model baked at the defaults (what a plain .nam player plays)
    np.testing.assert_allclose(doc["weights"], namp.bake_doc(doc), atol=EXPECTED["tolerance"])


def _audio_ok(z: np.ndarray, y: np.ndarray, spec: dict) -> bool:
    err = z.astype(np.float64) - y
    return (np.abs(err).max() <= spec["max_abs_rel"] * np.abs(y).max()
            and (err ** 2).sum() / (y.astype(np.float64) ** 2).sum() <= spec["esr"])


@pytest.mark.parametrize("case", EXPECTED["audio"]["cases"], ids=lambda c: c["output"])
def test_audio_vectors_match_the_reference_engine(case):
    """The audio vectors are NAM's PyTorch engine on the reference bake, and are not trivial."""
    spec = EXPECTED["audio"]
    x = np.fromfile(VEC / spec["input"], dtype="<f4")
    y = np.fromfile(VEC / case["output"], dtype="<f4")
    assert len(x) == len(y) > 6347 and np.abs(y).max() > 1e-3
    net = init_from_nam(namp.to_nam(namp.read(VEC / case["file"]), case["settings"], level_metadata=False)).eval()
    with torch.no_grad():
        z = net(torch.from_numpy(x)).numpy()
    assert _audio_ok(z, y, spec)
    assert not _audio_ok(z * 1.001, y, spec)  # the tolerance is tight enough to catch a 0.1% gain error


def test_mix_vector_is_format_1_1():
    doc = namp.read(VEC / "v11_lite_mix.namp")
    par = doc["metadata"]["parametric"]
    assert par["format_version"] == "1.1.0"
    mix = par["variants"][0]["conditioning"]["mix"]
    assert len(mix["deltas"]) == 4 and all(len(d) == len(doc["weights"]) for d in mix["deltas"])


def test_export_mix_bakes_like_the_torch_model(tmp_path):
    net = _net(5, 2, mix=4)
    doc = export_v1(KNOBS, [{"inputs": ["gain", "tone"], "net": net}], tmp_path / "m.namp")
    assert doc["metadata"]["parametric"]["format_version"] == "1.1.0"
    for k in ([0.1, 0.9], [1.0, 0.0]):
        np.testing.assert_allclose(namp.bake_doc(doc, dict(zip(["gain", "tone"], k))),
                                   _W(net.bake(k))._export_weights(), rtol=1e-5, atol=1e-6)


def test_export_rejects_inconsistent_files(tmp_path):
    net = _net(1, 2)
    sel = {"id": "voice", "name": "Voice", "type": "selector", "positions": 3, "default": 0}
    with pytest.raises(ValueError, match="selectors select variants"):
        export_v1([KNOBS[0], sel], [{"inputs": ["gain", "voice"], "net": net}], tmp_path / "a.namp")
    with pytest.raises(ValueError, match="takes 2 inputs"):
        export_v1(KNOBS, [{"inputs": ["gain"], "net": net}], tmp_path / "b.namp")
    with pytest.raises(ValueError, match="default positions"):
        export_v1([*KNOBS, sel], [{"when": {"voice": 1}, "inputs": ["gain", "tone"], "net": net}],
                  tmp_path / "c.namp")
    with pytest.raises(ValueError, match="not a position"):
        export_v1([*KNOBS, sel], [{"when": {"voice": 3}, "inputs": ["gain", "tone"], "net": net}, {
            "when": {"voice": 0}, "inputs": ["gain", "tone"], "net": net}], tmp_path / "d.namp")
    with pytest.raises(ValueError, match="unique"):
        export_v1([KNOBS[0], *KNOBS], [{"inputs": ["gain", "tone"], "net": net}], tmp_path / "e.namp")
    assert not list(tmp_path.iterdir())  # nothing invalid was written


def _mutated(path: str, edit) -> dict:
    doc = namp.load(VEC / path)
    edit(doc["metadata"]["parametric"], doc)
    return doc


def _set(obj, key, value):
    obj[key] = value


REFUSED = {
    # versions: a reader refuses newer minors (they may change the sound) and anything but 1.x
    "newer minor": (lambda p, d: _set(p, "format_version", "1.2.0"), "unsupported"),
    "newer major": (lambda p, d: _set(p, "format_version", "2.0.0"), "unsupported"),
    "major 0": (lambda p, d: _set(p, "format_version", "0.2.0"), "unsupported"),
    "malformed version": (lambda p, d: _set(p, "format_version", "1.1"), "MAJOR.MINOR.PATCH"),
    "mix in a 1.0 file": (lambda p, d: _set(p, "format_version", "1.0.0"), "needs format_version 1.1"),
    # controls
    "bad id": (lambda p, d: _set(p["controls"][0], "id", "Drive"), r"\[a-z0-9_\]\+"),
    "duplicate id": (lambda p, d: _set(p["controls"][1], "id", "drive"), "unique"),
    "unknown control type": (lambda p, d: _set(p["controls"][0], "type", "slider"), "unknown type"),
    "knob default out of range": (lambda p, d: _set(p["controls"][0], "default", 1.5), "default must be"),
    # variants
    "empty inputs": (lambda p, d: _set(p["variants"][0], "inputs", []), "non-empty"),
    "unknown input": (lambda p, d: p["variants"][0]["inputs"].__setitem__(0, "gian"), "not a knob or switch"),
    "missing activation": (lambda p, d: p["variants"][0]["conditioning"]["mlp"][0].pop("activation"),
                           "activation` is required"),
    "unknown activation": (lambda p, d: _set(p["variants"][0]["conditioning"]["mlp"][0], "activation", "tanh"),
                           "unknown activation"),
    "unknown conditioning": (lambda p, d: _set(p["variants"][0]["conditioning"], "type", "other"), "not supported"),
    "short base weights": (lambda p, d: p["variants"][0]["conditioning"]["base_weights"].pop(), "base_weights"),
    "short mix delta": (lambda p, d: p["variants"][0]["conditioning"]["mix"]["deltas"][0].pop(), "mix delta"),
    # the shared config: A2 Lite or Full only
    "FiLM config": (lambda p, d: _set(d["config"]["layers"][0]["activation_pre_film"], "active", True), "FiLM"),
    "4 channels": (lambda p, d: d["config"]["layers"][0].update(channels=4, bottleneck=4), "channels must be 3 or 8"),
    "other dilations": (lambda p, d: d["config"]["layers"][0]["dilations"].__setitem__(0, 2), "dilations"),
}
REFUSED_SWITCH = {
    "selector as input": (lambda p, d: (p["controls"].append(
        {"id": "voice", "name": "Voice", "type": "selector", "positions": 3, "default": 0}),
        p["variants"][0]["inputs"].append("voice")), "never MLP inputs"),
    "knob in when": (lambda p, d: _set(p["variants"][0], "when", {"gain": 0}), "not a switch or selector"),
    "when position out of range": (lambda p, d: _set(p["variants"][1], "when", {"bright": 2}), "not a position"),
    "labels length": (lambda p, d: _set(p["controls"][2]["display"], "labels", ["Off"]), "one per position"),
    "switch default 0.5": (lambda p, d: _set(p["controls"][2], "default", 0.5), "default must be a position"),
    "defaults select no variant": (lambda p, d: _set(p["variants"][0], "when", {"bright": 1}), "default positions"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_reader_refuses(case):
    edit, match = REFUSED[case]
    doc = _mutated("v11_lite_mix.namp", edit)
    with pytest.raises(ValueError, match=match):
        namp.validate(doc)


@pytest.mark.parametrize("case", sorted(REFUSED_SWITCH))
def test_reader_refuses_switch_file(case):
    edit, match = REFUSED_SWITCH[case]
    doc = _mutated("v1_lite_switch.namp", edit)
    with pytest.raises(ValueError, match=match):
        namp.validate(doc)


def test_reader_accepts_and_bake_checks_settings():
    doc = namp.load(VEC / "v1_lite_switch.namp")
    older_patch = copy.deepcopy(doc)
    older_patch["metadata"]["parametric"]["format_version"] = "1.0.7"
    namp.validate(older_patch)  # patch versions never matter
    with pytest.raises(ValueError, match="unknown controls"):
        namp.bake_doc(doc, {"gian": 0.5})
    with pytest.raises(ValueError, match="not a position"):
        namp.bake_doc(doc, {"bright": 0.5})
    with pytest.raises(ValueError, match="not a .namp"):
        namp.validate({"metadata": {}})


def test_merge_keeps_the_highest_version():
    a, b = namp.load(VEC / "v11_lite_mix.namp"), namp.load(VEC / "v11_lite_mix.namp")
    a["metadata"]["parametric"]["format_version"] = "1.1.0"
    m = namp.merge_by_switch([a, b], {"id": "channel", "name": "Channel", "default": 1})
    assert m["metadata"]["parametric"]["format_version"] == "1.1.0"
    np.testing.assert_allclose(namp.bake_doc(m, {"channel": 0, "drive": 0.2}), namp.bake_doc(a, {"drive": 0.2}))
    with pytest.raises(ValueError, match="default position"):
        namp.merge_by_switch([a, b], {"id": "channel", "name": "Channel", "default": 2})


def test_to_nam_measures_loudness_at_the_baked_setting():
    doc = namp.read(VEC / "v1_lite_switch.namp")
    s = {"gain": 1.0, "tone": 0.0, "bright": 1}
    plain = namp.to_nam(doc, s)
    assert "parametric" not in plain["metadata"]
    np.testing.assert_allclose(plain["weights"], namp.bake_doc(doc, s))
    assert plain["metadata"]["loudness"] != doc["metadata"]["loudness"]  # the .namp's describes the default
    assert plain["metadata"] | level_metadata(plain) == plain["metadata"]
    at_default = namp.to_nam(doc)
    assert at_default["metadata"]["loudness"] == pytest.approx(doc["metadata"]["loudness"], abs=1e-4)
    bare = namp.to_nam(doc, s, level_metadata=False)
    assert "loudness" not in bare["metadata"] and "gain" not in bare["metadata"]


def test_cli(tmp_path, capsys):
    src = VEC / "v1_lite_switch.namp"
    cli.main(["info", str(src)])
    assert "bright" in capsys.readouterr().out
    cli.main(["bake", str(src), str(tmp_path / "x.nam"), "gain=0.9", "bright=1"])
    x = json.loads((tmp_path / "x.nam").read_text())
    assert x["weights"] == [float(w) for w in namp.bake_doc(namp.read(src), {"gain": 0.9, "bright": 1})]
    sf.write(tmp_path / "di.wav", (0.1 * np.random.default_rng(0).standard_normal(4800)).astype(np.float32), 48000)
    cli.main(["render", str(src), str(tmp_path / "di.wav"), str(tmp_path / "out.wav"), "gain=0.9"])
    y, sr = sf.read(tmp_path / "out.wav")
    assert sr == 48000 and len(y) == 4800 and np.isfinite(y).all()
    with pytest.raises(SystemExit, match="unsupported"):
        bad = namp.load(src)
        bad["metadata"]["parametric"]["format_version"] = "1.2.0"
        (tmp_path / "bad.namp").write_text(json.dumps(bad))
        cli.main(["info", str(tmp_path / "bad.namp")])


def test_reading_and_baking_do_not_import_training_dependencies():
    code = ("import sys, namp; d = namp.read(sys.argv[1]); namp.bake_doc(d, {'drive': 0.1}); "
            "namp.to_nam(d, level_metadata=False); "
            "bad = [m for m in ('torch', 'nam', 'pedalboard', 'auraloss', 'soundfile') if m in sys.modules]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code, str(VEC / "v11_lite_mix.namp")], check=True)

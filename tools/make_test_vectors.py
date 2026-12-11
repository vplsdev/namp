"""Generate the .namp conformance vectors (FORMAT.md section 5). Needs the `train` extra.

Writes tests/vectors/:
  v1_lite_switch.namp     1.0 file: 2 knobs + 1 switch, two variants, A2 Lite (3 ch), signed gain
  v11_lite_mix.namp       1.1 file: 3 knobs, one variant with knob-driven weight mixing (4 deltas)
  expected.json           bake cases: for each file and listed setting, the baked A2 weight stream
                          (reference: namp.bake_doc); audio cases: see below
  audio/input.f32         0.25 s test input at 48 kHz (raw little-endian float32, mono)
  audio/<file>.<n>.f32    the output of NAM's reference engine (PyTorch, neural-amp-modeler) for
                          that input, with the weights baked at audio case n of that file

Deterministic (fixed seeds, fixed file date). Run:  uv run python tools/make_test_vectors.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from nam.models import init_from_nam

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import namp  # noqa: E402
from namp.export import export_v1  # noqa: E402
from namp.knobnet import KnobA2  # noqa: E402

OUT = REPO / "tests" / "vectors"
DATE = {"year": 2026, "month": 11, "day": 20, "hour": 15, "minute": 54, "second": 34}
SAMPLE_RATE = 48_000
AUDIO_SAMPLES = 12_000  # 0.25 s: longer than the A2 receptive field (6,347 samples)
# Audio tolerance (FORMAT.md section 5), measured on the reference output y and a player's output z:
#   max |z - y| <= AUDIO_MAX_ABS * max |y|   and   ESR = sum (z - y)^2 / sum y^2 <= AUDIO_ESR
AUDIO_MAX_ABS = 1e-4
AUDIO_ESR = 1e-8


def model(seed: int, n_knobs: int, mix: int = 0) -> KnobA2:
    torch.manual_seed(seed)
    net = KnobA2(n_knobs=n_knobs, channels=3, hidden=16, out_gain=True, mix=mix)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net.eval()


def test_input() -> np.ndarray:
    """Decaying 110 Hz plucks plus a little noise, peak about 0.5."""
    t = np.arange(AUDIO_SAMPLES) / SAMPLE_RATE
    pluck = 0.45 * np.sin(2 * np.pi * 110 * t) * np.exp(-12.0 * np.mod(t, 0.125))
    noise = 0.03 * np.random.default_rng(0).standard_normal(AUDIO_SAMPLES)
    return (pluck + noise).astype(np.float32)


def render(doc: dict, settings: dict, x: np.ndarray) -> np.ndarray:
    """NAM's PyTorch engine on the weights baked at `settings` (zero history before the input)."""
    net = init_from_nam(namp.to_nam(doc, settings, level_metadata=False)).eval()
    with torch.no_grad():
        return net(torch.from_numpy(x)).numpy().astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audio").mkdir(exist_ok=True)
    controls = [
        {"id": "gain", "name": "Gain", "type": "knob", "default": 0.4, "display": {"min": 0, "max": 10}},
        {"id": "tone", "name": "Tone", "type": "knob", "default": 0.6},
        {"id": "bright", "name": "Bright", "type": "switch", "default": 0, "display": {"labels": ["Off", "On"]}},
    ]
    variants = [{"when": {"bright": 0}, "inputs": ["gain", "tone"], "net": model(10, 2)},
                {"when": {"bright": 1}, "inputs": ["gain", "tone"], "net": model(11, 2)}]
    v1 = export_v1(controls, variants, OUT / "v1_lite_switch.namp",
                   user_metadata={"name": "Test vector", "gear_type": "amp", "input_level_dbu": 12.0},
                   capture={"signal": {"id": "nam_v3", "seconds_per_setting": 20}})
    mix_controls = [{"id": k, "name": k.capitalize(), "type": "knob", "default": d}
                    for k, d in (("drive", 0.5), ("tone", 0.3), ("level", 0.8))]
    v11 = export_v1(mix_controls, [{"when": {}, "inputs": ["drive", "tone", "level"], "net": model(13, 3, mix=4)}],
                    OUT / "v11_lite_mix.namp")
    docs = {"v1_lite_switch.namp": v1, "v11_lite_mix.namp": v11}
    for name, doc in docs.items():  # pin NAM's export date so regenerating changes nothing
        doc["metadata"]["date"] = DATE
        (OUT / name).write_text(json.dumps(doc))
    settings = {
        "v1_lite_switch.namp": [{}, {"gain": 0.0, "tone": 1.0, "bright": 0}, {"gain": 1.0, "tone": 0.0, "bright": 1},
                                {"gain": 0.25, "tone": 0.75, "bright": 1}, {"gain": 1.7, "tone": -0.2, "bright": 0}],
        "v11_lite_mix.namp": [{}, {"drive": 0.0, "tone": 1.0, "level": 0.5}, {"drive": 1.0, "tone": 0.25, "level": 0.0},
                              {"drive": 1.3, "tone": 0.6, "level": -0.1}],
    }
    cases = {name: [{"settings": s, "weights": [float(x) for x in namp.bake_doc(docs[name], s)]} for s in ss]
             for name, ss in settings.items()}

    audio_settings = {
        "v1_lite_switch.namp": [{}, {"gain": 1.0, "tone": 0.0, "bright": 1}],
        "v11_lite_mix.namp": [{}, {"drive": 1.0, "tone": 0.25, "level": 0.0}],
    }
    x = test_input()
    x.astype("<f4").tofile(OUT / "audio" / "input.f32")
    audio_cases = []
    for name, ss in audio_settings.items():
        for n, s in enumerate(ss):
            out = f"audio/{name.removesuffix('.namp')}.{n}.f32"
            render(docs[name], s, x).astype("<f4").tofile(OUT / out)
            audio_cases.append({"file": name, "settings": s, "output": out})

    (OUT / "expected.json").write_text(json.dumps({
        "tolerance": 1e-6,
        "note": "Bake cases: missing controls take their defaults; knob values outside 0..1 are clamped. "
                "Baked weights must match within `tolerance` (absolute). Audio cases: process `input` "
                "(zero history before it) with the weights baked at `settings`; the output z must satisfy "
                "max|z - y| <= max_abs_rel * max|y| and sum((z - y)^2) / sum(y^2) <= esr against y = `output`.",
        "cases": cases,
        "audio": {"input": "audio/input.f32", "sample_rate": SAMPLE_RATE, "format": "float32 little-endian, mono",
                  "max_abs_rel": AUDIO_MAX_ABS, "esr": AUDIO_ESR, "cases": audio_cases},
    }))
    print("wrote", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()

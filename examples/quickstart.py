"""Train a tiny parametric model of a synthetic drive pedal and write it as a .namp.

The "pedal" is tanh distortion with a Drive knob (1x..20x) and a Level knob (-30..0 dB). A real
capture records the gear's output at many settings instead (see namp.render).

    uv run python examples/quickstart.py            # a few minutes on a laptop CPU
    uv run namp info out/quickstart.namp
    uv run namp render out/quickstart.namp di.wav wet.wav drive=0.8 level=0.5

The model is far from converged (a real capture trains for tens of thousands of steps); the point
is the workflow: takes -> namp.api.train_model -> namp.export.export_v1 -> bake/play.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import namp
from namp import api
from namp import model as M
from namp.export import export_v1
from namp.render import random_points

OUT = Path("out")
STEPS = 60
STEPS_PER_REPORT = 20


def pedal(x: np.ndarray, drive: float, level: float) -> np.ndarray:
    return (10 ** ((level - 1) * 1.5) * np.tanh((1 + 19 * drive) * x)).astype(np.float32)


def main() -> None:
    # The input signal must have the NAM v3 layout: training audio first, then a held-out tail of
    # M.V3_VALIDATE_LEN samples. Here: 25 s of band-limited noise at 48 kHz.
    rng = np.random.default_rng(0)
    n = M.V3_TRAIN_START + M.V3_VALIDATE_LEN + 300_000
    x = np.convolve(rng.standard_normal(n), np.ones(4) / 4, mode="same").astype(np.float32) * 0.3

    # Takes: (output audio, [control values in 0..1]) at spread-out settings.
    settings = random_points(2, 8, seed=0)
    takes = [(pedal(x, d, lv), [d, lv]) for d, lv in settings]

    def progress(p: dict) -> None:
        if p["step"] % STEPS_PER_REPORT == 0:
            print(f"step {p['step']}/{p['steps']}  val ESR {p['val_esr']:.3f}", flush=True)

    # A2 Lite (3 channels) and a few dozen steps keep this quick; real captures use the preset's steps.
    model_path = api.train_model(takes, x, OUT / "quickstart.pt", preset="capture-software", steps=STEPS,
                                 channels=3, val_every=STEPS_PER_REPORT, checkpoint=False, device="cpu",
                                 on_progress=progress)
    net, _ = M.load(model_path, "cpu")

    controls = [
        {"id": "drive", "name": "Drive", "type": "knob", "default": 0.5, "display": {"min": 0, "max": 10}},
        {"id": "level", "name": "Level", "type": "knob", "default": 0.7},
    ]
    doc = export_v1(controls, [{"when": {}, "inputs": ["drive", "level"], "net": net}],
                         OUT / "quickstart.namp", user_metadata={"name": "Quickstart drive"})
    print(namp.describe(doc))

    # Bake = the A2 weights at one setting; a player does this whenever a knob moves.
    weights = namp.bake_doc(doc, {"drive": 0.9, "level": 0.4})
    print(f"baked {len(weights)} A2 weights at drive=0.9 level=0.4 -> {OUT / 'quickstart.namp'}")


if __name__ == "__main__":
    main()

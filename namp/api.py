"""Library API for apps: train and evaluate knob-conditioned A2 models from in-memory takes.

A take is (output audio, control values): the device's output recorded while playing the
NAM v3 capture signal `x` (float32, 48 kHz, same length and alignment as x) at one setting of
the controls, each normalized to 0..1. Training uses the same loop as `python -m namp.train`
(namp.train._train); validation and evaluation use the held-out last V3_VALIDATE_LEN samples.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import model as M
from .train import LowDiskSpaceError, _train, default_args, default_device  # noqa: F401 (re-exported)

SAMPLE_RATE = 48_000

# Frozen training recipes. Never change a preset's values in place: add a new name instead,
# so a model's "preset" in its metadata always means the same recipe.
PRESETS: dict[str, dict] = {
    "capture-v1": {"arch": "knob", "channels": 8, "out_gain": True, "loss": "esr", "train_seconds": 20.0,
                   "steps_small": 6000, "steps_large": 24000, "small_max_settings": 150},
    # Plugin captures render the whole signal for every setting, so train on all of it: the short
    # 20 s excerpts of capture-v1 are quiet and leave hot DIs under-distorted.
    # Steps raised from 6k to 24k for small captures.
    "capture-software": {"arch": "knob", "channels": 8, "out_gain": True, "loss": "esr", "train_seconds": 0.0,
                         "steps_small": 24000, "steps_large": 48000, "small_max_settings": 150},
    # 32 knob-mixed weight directions, a 256-wide knob MLP and mean log-ESR loss (mean null dB, so
    # clean settings keep improving instead of the worst ones dominating). Still bakes to A2.
    "capture-software-v2": {"arch": "knob", "channels": 8, "out_gain": True, "loss": "logesr", "train_seconds": 0.0,
                            "mix": 32, "hidden": 256,
                            "steps_small": 32000, "steps_large": 64000, "small_max_settings": 150},
}

Take = tuple[np.ndarray, list[float]]


def preset_steps(n_settings: int, preset: str = "capture-v1") -> int:
    """Training steps for a capture of n_settings: steps_small up to small_max_settings, else steps_large."""
    p = PRESETS[preset]
    return p["steps_small"] if n_settings <= p["small_max_settings"] else p["steps_large"]


def _check_takes(takes: list[Take], x: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    if not takes:
        raise ValueError("no takes")
    if len(x) <= M.V3_TRAIN_START + M.V3_VALIDATE_LEN:
        raise ValueError(f"x has {len(x)} samples; too short for the v3 capture signal layout")
    ys = []
    for i, (y, _) in enumerate(takes):
        # float16 takes (also memory-mapped) stay as they are: the sampler converts each batch, so
        # hundreds of full-length takes don't need 4 bytes per sample in RAM.
        if not (isinstance(y, np.ndarray) and y.dtype in (np.float16, np.float32)):
            y = np.asarray(y, dtype=np.float32)
        if y.ndim != 1 or len(y) != len(x):
            raise ValueError(f"take {i}: audio must be mono and as long as x ({len(x)} samples), got {y.shape}")
        ys.append(y)
    n = {len(k) for _, k in takes}
    if len(n) != 1:
        raise ValueError(f"takes have different numbers of control values: {sorted(n)}")
    knobs = np.array([list(k) for _, k in takes], dtype=np.float32).reshape(len(takes), -1)
    return ys, knobs


def train_model(takes: list[Take], x: np.ndarray, out: Path, preset: str = "capture-v1", steps: int | None = None,
                device: str | None = None, on_progress: Callable[[dict], None] | None = None,
                checkpoint: bool = True, should_stop: Callable[[], bool] | None = None,
                val_every: int | None = None, channels: int | None = None,
                switch_bases: list[int] | None = None, mix: int = 0) -> Path:
    """Train a model on in-memory takes with a frozen preset; returns `out`.

    steps: None = the preset's rule (preset_steps). on_progress receives
    {"step", "steps", "val_esr", "eta_s"} after every step (val_esr: latest validation mean ESR,
    None before the first validation). With checkpoint=True, state is saved to
    out.with_suffix(".ckpt.pt") at every validation and when stopped, and a later call with the
    same arguments resumes from it. should_stop is polled after every step; when it returns True
    training stops early and `out` is returned, holding the best model validated so far (it does
    not exist if no validation has run yet). Silent (no stdout). Raises LowDiskSpaceError (a
    RuntimeError) when the system disk is nearly full, after saving the checkpoint if enabled.
    val_every: validate (and checkpoint) every this many steps; None = the trainer's default.
    channels: override the preset's channel count. switch_bases: control indices (switches) whose
    on/off combinations each get their own base network (KnobA2 switch_bases); None = none.
    mix: number of knob-mixed weight change sets (KnobA2 mix); 0 = the preset's (FiLM only if unset).
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; known: {sorted(PRESETS)}")
    p = PRESETS[preset]
    x = np.asarray(x, dtype=np.float32)
    ys, knobs = _check_takes(takes, x)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    args = default_args(
        out=out, arch=p["arch"], channels=channels or p["channels"], out_gain=p["out_gain"], loss=p["loss"],
        train_seconds=p["train_seconds"], steps=steps if steps is not None else preset_steps(len(takes), preset),
        checkpoint=checkpoint, device=device or default_device(),
    )
    args.mix = int(mix or p.get("mix", 0))
    if "hidden" in p:
        args.hidden = int(p["hidden"])
    if val_every is not None:
        if int(val_every) < 1:
            raise ValueError("val_every must be at least 1")
        args.val_every = int(val_every)
    meta = {"target": None, "knobs": [f"control{i}" for i in range(knobs.shape[1])], "renders": [], "snapshot": None,
            "preset": preset}
    if switch_bases and any(not 0 <= i < knobs.shape[1] for i in switch_bases):
        raise ValueError(f"switch_bases {switch_bases} out of range for {knobs.shape[1]} controls")
    _train(args, x, SAMPLE_RATE, ys, knobs, meta, switch_bases=switch_bases, on_progress=on_progress,
           should_stop=should_stop)
    return out


def evaluate(model_path: Path, takes: list[Take], x: np.ndarray, device: str | None = None) -> list[dict]:
    """Score a model on the held-out tail (last V3_VALIDATE_LEN samples) of each take.

    Returns one {"knobs", "esr", "spec_db"} per take, in order."""
    device = device or default_device()
    x = np.asarray(x, dtype=np.float32)
    ys, _ = _check_takes(takes, x)
    net, _ = M.load(Path(model_path), device)
    xv = x[-M.V3_VALIDATE_LEN :]
    rows = []
    for y, (_, k) in zip(ys, takes):
        pred = M.predict(net, xv, list(k), device)
        tgt = y[-M.V3_VALIDATE_LEN :]
        rows.append({"knobs": list(k), "esr": M.esr(pred, tgt), "spec_db": M.spec_db(pred, tgt)})
    return rows

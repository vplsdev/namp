"""A2 WaveNet with knob conditioning, built from NAM's own architecture code.

Knobs enter as extra *input channels* held constant over time: the network sees
(B, 1 + K, L) = [audio, knob_1, ..., knob_K]. NAM's WaveNet feeds its input to
every layer through the input mixer, so each layer gets a knob-dependent bias.
With K = 0 this is exactly the stock A2 network (a snapshot model).
"""

from __future__ import annotations

import copy
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from nam.models.wavenet._wavenet import WaveNet

# NAM v3 capture signal layout (nam.train.core._V3_DATA_INFO)
V3_TRAIN_START = 480_000
V3_VALIDATE_LEN = 432_000


def a2_config(channels: int = 8) -> dict:
    """Stock A2 sub-network config from the installed NAM trainer (3 = Lite, 8 = Full)."""
    cfg = json.loads((files("nam.train._resources") / "config_model_packed.json").read_text())
    subs = {s["name"]: s["config"] for s in cfg["net"]["config"]["submodels"]}
    key = f"channels_{channels}"
    if key in subs:
        return copy.deepcopy(subs[key])
    # Other widths: same topology as A2-Full with a different channel count.
    c = copy.deepcopy(subs["channels_8"])
    c["layers_configs"][0]["channels"] = channels
    return c


def build(n_knobs: int, channels: int = 8, film: list[str] | None = None) -> tuple[WaveNet, dict]:
    """film: NAM FiLM insertion points (e.g. ["activation_pre_film"]) driven by [audio, knobs].

    FiLM layers are initialized to identity (scale 1, shift 0) so training starts
    from the plain additive-conditioning model.
    """
    config = a2_config(channels)
    for lc in config["layers_configs"]:
        lc["input_size"] = 1 + n_knobs
        lc["condition_size"] = 1 + n_knobs
        if film:
            lc["film_params"] = {name: {"active": True, "shift": True} for name in film}
    net = WaveNet.init_from_config(copy.deepcopy(config))
    if film:
        _identity_init_film(net)
    return net, config


def _identity_init_film(net: torch.nn.Module) -> None:
    from nam.models.wavenet._film import FiLM

    n = 0
    for m in net.modules():
        if isinstance(m, FiLM):
            conv = m._film
            dim = conv.out_channels // (2 if m.shift else 1)
            with torch.no_grad():
                conv.weight.zero_()
                conv.bias.zero_()
                conv.bias[:dim] = 1.0
            n += 1
    if n == 0:
        raise RuntimeError("FiLM requested but no FiLM modules were built")


def with_knobs(audio: torch.Tensor, knobs: torch.Tensor) -> torch.Tensor:
    """(B, L) audio + (B, K) knobs -> (B, 1 + K, L) network input."""
    b, n = audio.shape
    return torch.cat([audio[:, None, :], knobs[:, :, None].expand(b, knobs.shape[1], n)], dim=1)


@torch.no_grad()
def predict(net: WaveNet, audio: np.ndarray, knobs: list[float], device: str, chunk: int = 65_536) -> np.ndarray:
    """Run the model over a long 1-D signal; output[i] is the prediction for audio[i].

    The first receptive_field - 1 samples are predicted from zero-padded history.
    """
    rf = net.receptive_field
    x = np.concatenate([np.zeros(rf - 1, dtype=np.float32), audio.astype(np.float32)])
    k = torch.tensor([knobs], dtype=torch.float32, device=device)
    out = []
    for start in range(0, len(audio), chunk):
        seg = torch.from_numpy(x[start : start + chunk + rf - 1]).to(device)[None]
        out.append(net(with_knobs(seg, k))[0, 0].float().cpu().numpy())
    return np.concatenate(out)[: len(audio)]


# Energy floor for ESR (mean square; -90 dBFS RMS). Output-level knobs at 0 give true silence,
# where ESR is undefined; same floor as the training loss. Above it, ESR is unchanged.
ESR_FLOOR = 1e-9


def esr(pred: np.ndarray, target: np.ndarray) -> float:
    """Error-to-signal ratio, mean((pred - target)^2) / mean(target^2), with a -90 dBFS energy floor."""
    return float(np.mean((pred - target) ** 2) / max(float(np.mean(target**2)), ESR_FLOOR))


def spec_db(pred: np.ndarray, target: np.ndarray, sizes=(512, 2048, 8192)) -> float:
    """Spectral distance in dB: mean |20 log10 |STFT(pred)| - 20 log10 |STFT(target)|| over
    several resolutions, on time-frequency bins within 60 dB of the target's peak. Unlike ESR it
    ignores phase/timing, so it tracks what the ear hears on heavily saturated tones (where a close
    match by ear can still score ESR ~1)."""
    out = []
    for n in sizes:
        hop, win = n // 4, np.hanning(n).astype(np.float32)
        frames = (len(target) - n) // hop
        idx = np.arange(n)[None] + hop * np.arange(frames)[:, None]
        P = np.abs(np.fft.rfft(pred[idx] * win, axis=1))
        T = np.abs(np.fft.rfft(target[idx] * win, axis=1))
        tdb, pdb = 20 * np.log10(T + 1e-9), 20 * np.log10(P + 1e-9)
        mask = tdb > tdb.max() - 60
        out.append(float(np.mean(np.abs(np.maximum(pdb, tdb.max() - 60)[mask] - tdb[mask]))))
    return float(np.mean(out))


def band_db(pred: np.ndarray, target: np.ndarray, lo: float = 4000.0, hi: float = 12000.0,
            sr: int = 48_000, n: int = 4096) -> float:
    """Level difference in one frequency band, in dB: + means the target (real gear) has more
    energy there than the model. 4-12 kHz is where missing high-end distortion shows up."""
    hop, win = n // 2, np.hanning(n).astype(np.float32)
    frames = (len(target) - n) // hop
    idx = np.arange(n)[None] + hop * np.arange(frames)[:, None]
    f = np.fft.rfftfreq(n, 1 / sr)
    m = (f >= lo) & (f < hi)
    def e(x):
        return float(np.sum(np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, m] ** 2)) + 1e-30
    return 10 * float(np.log10(e(target) / e(pred)))


def save(path: Path, net: torch.nn.Module, config: dict, meta: dict) -> None:
    """Write a checkpoint (state_dict + architecture config + metadata) that `load` reads back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "config": config, "meta": meta}, path)


def load(path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    """Load a namp checkpoint (KnobA2 or input-channel WaveNet) in eval mode; returns (net, meta)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["config"].get("arch") == "knob":
        from .knobnet import KnobA2

        c = ckpt["config"]
        net = KnobA2(c["n_knobs"], c["channels"], c["hidden"], c.get("out_gain", False), c.get("switch_bases"),
                      c.get("mix", 0))
    else:
        net = WaveNet.init_from_config(copy.deepcopy(ckpt["config"]))
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval(), ckpt["meta"]

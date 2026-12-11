"""Train a parametric (knob-conditioned) or snapshot A2 model on plugin renders.

Loss and optimizer follow NAM's stock A2 recipe: MSE + 5e-4 * multi-resolution
STFT, Adam lr 4e-3 with exponential decay. Validation is ESR on the held-out
last 9 s of the v3 signal for every training setting.

Usage:
  # parametric: all settings in a render folder
  python -m namp.train data/renders/dm_rat/train40 --steps 8000 --out data/models/rat_param40.pt
  # snapshot baseline: one setting, no knob inputs
  python -m namp.train data/renders/dm_rat/grid5 --snapshot 62 --steps 2000 --out data/models/rat_snap62.pt
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from auraloss.freq import MultiResolutionSTFTLoss

from . import model as M


def load_renders(render_dirs: list[Path], snapshot: int | None, where: str | None = None):
    """Load one or more render folders of the same target (same input signal and knobs).

    where: keep only settings matching e.g. "pull=1,input=1" (knob name = value, exact)."""
    if snapshot is not None and len(render_dirs) != 1:
        raise ValueError("--snapshot takes exactly one render folder")
    manifests = [json.loads((d / "manifest.json").read_text()) for d in render_dirs]
    manifest = manifests[0]
    for m in manifests[1:]:
        if (m["target"], m["knobs"]) != (manifest["target"], manifest["knobs"]):
            raise ValueError("Render folders differ in target or knobs")
    inputs = {d: m["input"] for d, m in zip(render_dirs, manifests)}
    renders = [(d, r) for d, m in zip(render_dirs, manifests) for r in m["renders"]]
    if where:
        keep = {id(r) for r in filter_where([r for _, r in renders], manifest["knobs"], where)}
        renders = [(d, r) for d, r in renders if id(r) in keep]
        if not renders:
            raise ValueError(f"No settings match --where {where}")
    if snapshot is not None:
        renders = [renders[snapshot]]
    signals = {}
    for path in dict.fromkeys(inputs.values()):
        signals[path], sr = sf.read(resolve_input(path), dtype="float32")
    if len(signals) == 1:
        x = signals[manifest["input"]] if manifest["input"] in signals else next(iter(signals.values()))
    else:  # folders rendered from different input signals (e.g. a louder copy): one input per setting
        if len({len(v) for v in signals.values()}) != 1:
            raise ValueError("Input signals of the render folders differ in length")
        x = [signals[inputs[d]] for d, _ in renders]
    ys = [cached_render(d / r["file"]) for d, r in renders]
    knobs = [[] if snapshot is not None else r["knobs"] for _, r in renders]
    renders = [r for _, r in renders]
    return manifest, x, sr, ys, np.array(knobs, dtype=np.float32).reshape(len(ys), -1), renders


def filter_where(renders: list[dict], knob_names: list[str], where: str) -> list[dict]:
    """Renders whose knobs match every "name=value" in where (comma-separated, exact match)."""
    conds = []
    for cond in where.split(","):
        name, _, value = cond.partition("=")
        if name.strip() not in knob_names:
            raise ValueError(f"--where: unknown knob {name.strip()!r}; known: {knob_names}")
        conds.append((knob_names.index(name.strip()), float(value)))
    return [r for r in renders if all(abs(r["knobs"][i] - v) < 1e-6 for i, v in conds)]


def resolve_input(path: str) -> str:
    """The manifest stores an absolute path; on another machine fall back to the repo copy."""
    if Path(path).exists():
        return path
    local = Path(__file__).resolve().parent.parent / "data" / "signals" / Path(path).name
    if local.exists():
        return str(local)
    raise FileNotFoundError(f"Input signal not found: {path} (nor {local})")


def cached_render(wav: Path) -> np.ndarray:
    """Memory-mapped float16 copy of a render (kept next to it), so large training sets
    don't have to fit in RAM. float16 keeps ~-66 dB relative precision at any level."""
    cache = wav.with_suffix(".f16.npy")
    if cache.exists() and not wav.exists():  # portable bundles (e.g. Colab) ship only the caches
        return np.load(cache, mmap_mode="r")
    if not cache.exists() or cache.stat().st_mtime < wav.stat().st_mtime:
        y, _ = sf.read(wav, dtype="float32")
        tmp = cache.with_suffix(".tmp.npy")
        np.save(tmp, y.astype(np.float16))
        tmp.replace(cache)
    return np.load(cache, mmap_mode="r")


class Sampler:
    """Random (setting, offset) training windows from the training region of the v3 signal."""

    def __init__(self, x, ys, knobs, rf, seg, seed, train_seconds: float = 0.0, chunk_seconds: float = 2.5,
                 sr: int = 48_000, rotate: bool = False, excerpts: str = "even"):
        # x: the input signal, or a list with one input per setting (same length)
        self.xs = x if isinstance(x, list) else None
        x = x[0] if isinstance(x, list) else x
        self.x, self.ys, self.knobs, self.rf, self.seg = x, ys, knobs, rf, seg
        self.lo = M.V3_TRAIN_START
        self.hi = len(x) - M.V3_VALIDATE_LEN - (seg + rf - 1)
        self.rng = np.random.default_rng(seed)
        # Short capture signal: only these evenly spaced excerpts of the training region are used
        # (the same for every setting), simulating a condensed capture signal of train_seconds.
        self.chunks = None
        if train_seconds:
            n = self.seg + self.rf - 1
            clen = int(chunk_seconds * sr)
            if clen < n:
                raise ValueError(f"--chunk-seconds must be >= {n / sr:.2f} s (one training window)")
            k = max(1, int(round(train_seconds / chunk_seconds)))
            region_end = len(x) - M.V3_VALIDATE_LEN
            if excerpts == "loud":
                # excerpts spread over the signal's loudness range, quietest to loudest, so a short
                # signal still covers the hot input levels players use
                grid = np.arange(self.lo, region_end - clen + 1, clen)
                rms = np.array([np.sqrt(np.mean(np.square(x[g : g + clen], dtype=np.float64))) for g in grid])
                order = np.argsort(rms)
                starts = np.sort(grid[order[np.linspace(0, len(grid) - 1, k).round().astype(int)]])
            else:
                starts = np.linspace(self.lo, region_end - clen, k).astype(int)
            self.chunks = [(int(c), int(c + clen - n)) for c in starts]  # allowed window starts per chunk
            # rotate: each setting gets its own k excerpts out of all non-overlapping ones, so the
            # union over settings covers the whole signal (same seconds per setting).
            self.per_setting = None
            if rotate:
                grid = np.arange(self.lo, region_end - clen + 1, clen)
                g = len(grid)
                stride = max(1, g // k)
                self.per_setting = [[(int(grid[(i + j * stride) % g]), int(grid[(i + j * stride) % g] + clen - n))
                                     for j in range(k)] for i in range(len(ys))]

    def batch(self, b: int):
        idx = self.rng.integers(0, len(self.ys), b)
        if self.chunks is None:
            start = self.rng.integers(self.lo, self.hi, b)
        elif getattr(self, "per_setting", None) is not None:
            start = []
            for i in idx:
                a, e = self.per_setting[i][self.rng.integers(0, len(self.per_setting[i]))]
                start.append(self.rng.integers(a, e + 1))
            start = np.array(start)
        else:
            which = self.rng.integers(0, len(self.chunks), b)
            start = np.array([self.rng.integers(self.chunks[w][0], self.chunks[w][1] + 1) for w in which])
        n = self.seg + self.rf - 1
        xa = np.stack([(self.xs[i] if self.xs is not None else self.x)[s : s + n] for i, s in zip(idx, start)])
        # Network output i corresponds to input position i + rf - 1.
        ya = np.stack([np.asarray(self.ys[i][s + self.rf - 1 : s + n], dtype=np.float32) for i, s in zip(idx, start)])
        return xa, self.knobs[idx], ya, idx


MIN_FREE_GB = float(__import__("os").environ.get("NAMP_MIN_FREE_GB", "1.5"))


class LowDiskSpaceError(RuntimeError):
    """The system disk is nearly full; training stopped to protect it (the CLI exits with this message)."""


def check_system_disk() -> None:
    """Stop before swap can fill the disk that holds the home directory (and, on macOS, the system's data)."""
    import shutil

    free = shutil.disk_usage(Path.home()).free / 1e9
    if free < MIN_FREE_GB:
        raise LowDiskSpaceError(f"Only {free:.1f} GB free on the system disk (< {MIN_FREE_GB} GB); "
                                "stopping to protect it.")


def validate(net, x, ys, knobs, device) -> list[float]:
    """x: the input signal, or one input per setting."""
    net.eval()
    xs = x if isinstance(x, list) else [x] * len(ys)
    out = [M.esr(M.predict(net, xi[-M.V3_VALIDATE_LEN :], list(k), device),
                 np.asarray(y[-M.V3_VALIDATE_LEN :], dtype=np.float32))
           for xi, y, k in zip(xs, ys, knobs)]
    net.train()
    return out


def default_device() -> str:
    """cuda, else mps (Apple GPU), else cpu."""
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def build_parser() -> argparse.ArgumentParser:
    """The `python -m namp.train` options (also the defaults of namp.api via default_args)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("renders", type=Path, nargs="+", help="one or more render folders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--snapshot", type=int, help="train a snapshot model on this render index only")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seg", type=int, default=32_768)
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--film", nargs="*", default=[], help="FiLM insertion points, e.g. activation_pre_film")
    ap.add_argument("--arch", choices=["input", "knob"], default="input",
                    help="input: knobs as extra input channels; knob: bakeable knob-conditioned A2 (namp.knobnet)")
    ap.add_argument("--hidden", type=int, default=64, help="knob MLP width (--arch knob)")
    ap.add_argument("--out-gain", action="store_true", help="knob-conditioned output gain (--arch knob; bakeable)")
    ap.add_argument("--where", help='train only on settings matching e.g. "pull=1,input=1"')
    ap.add_argument("--train-seconds", type=float, default=0.0,
                    help="simulate a short capture signal: train only on this many seconds per setting "
                         "(evenly spaced excerpts of the training region); 0 = all ~171 s")
    ap.add_argument("--chunk-seconds", type=float, default=2.5, help="excerpt length for --train-seconds")
    ap.add_argument("--excerpts", choices=["even", "loud"], default="even",
                    help="with --train-seconds: evenly spaced excerpts, or excerpts spread over the loudness range")
    ap.add_argument("--rotate", action="store_true",
                    help="with --train-seconds: different excerpts per setting, covering the whole signal overall")
    ap.add_argument("--checkpoint", action="store_true",
                    help="save full training state at every validation and resume from it if present")
    ap.add_argument("--switch-bases", action="store_true",
                    help="separate base A2 weights per switch combination (--arch knob)")
    ap.add_argument("--level-weight", type=float, default=1.0, help="weight of the log-level fit (--out-gain)")
    ap.add_argument("--force-level-frac", type=float, default=0.7,
                    help="fraction of steps that use measured levels instead of predicted ones (--out-gain)")
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--lr-final", type=float, default=2e-4)
    ap.add_argument("--mrstft-weight", type=float, default=5e-4)
    ap.add_argument("--pre-emph-weight", type=float, default=0.0,
                    help="add an ESR term on pre-emphasized (high-passed) audio, weighting high-end detail")
    ap.add_argument("--pre-emph-coef", type=float, default=0.85, help="1st-order pre-emphasis y[n] - c*y[n-1]")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--loss", choices=["mse", "esr", "logesr"], default="mse",
                    help="esr: error relative to each setting's energy (level-independent; for knobs like master)")
    ap.add_argument("--init", type=Path, help="warm-start from this checkpoint (same architecture)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=default_device())
    return ap


def default_args(**overrides) -> argparse.Namespace:
    """The CLI's defaults as a namespace (no render folders), with overrides; for library callers."""
    args = argparse.Namespace(**{a.dest: a.default for a in build_parser()._actions if a.dest != "help"})
    args.renders = []
    for k, v in overrides.items():
        if not hasattr(args, k):
            raise TypeError(f"unknown training option {k!r}")
        setattr(args, k, v)
    return args


def _log_stdout(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    try:
        _main()
    except LowDiskSpaceError as e:
        raise SystemExit(str(e)) from None


def _main() -> None:
    args = build_parser().parse_args()
    check_system_disk()
    manifest, x, sr, ys, knobs, renders = load_renders(args.renders, args.snapshot, args.where)
    if args.arch == "knob" and knobs.shape[1] == 0:
        raise SystemExit("--arch knob needs a parametric training set")
    sw = [manifest["knobs"].index(n) for n in manifest.get("switches", [])] if args.switch_bases else []
    meta = {
        "target": manifest["target"],
        "knobs": [] if args.snapshot is not None else manifest["knobs"],
        "renders": [str(d) for d in args.renders],
        "snapshot": None if args.snapshot is None else {"index": args.snapshot, "knobs": renders[0]["knobs"]},
    }
    _train(args, x, sr, ys, knobs, meta, switch_bases=sw, log=_log_stdout)


def _train(args: argparse.Namespace, x: np.ndarray, sr: int, ys, knobs: np.ndarray, meta: dict,
           switch_bases: list[int] | None = None,
           on_progress: Callable[[dict], None] | None = None,
           should_stop: Callable[[], bool] | None = None,
           log: Callable[[str], None] | None = None) -> bool:
    """The training loop shared by the CLI and namp.api.

    ys: per-setting target audio aligned to x; knobs: (settings, K) float32. meta: model metadata
    (target, knobs, renders, snapshot); training settings are added here. on_progress gets
    {"step", "steps", "val_esr", "eta_s"} after every step (val_esr: latest validation mean, None
    before the first). should_stop is polled after every step: when it returns True, training
    state is checkpointed (if args.checkpoint) and the function returns False. Returns True when
    training ran to args.steps. log receives the progress lines the CLI prints (None = silent).
    Raises LowDiskSpaceError when the system disk is nearly full, after checkpointing if enabled."""
    log = log or (lambda msg: None)
    check_system_disk()
    torch.manual_seed(args.seed)
    n_knobs = knobs.shape[1]
    if args.arch == "knob":
        from .knobnet import KnobA2

        if n_knobs == 0:
            raise ValueError("--arch knob needs a parametric training set")
        sw = list(switch_bases or [])
        mix = int(getattr(args, "mix", 0) or 0)
        net = KnobA2(n_knobs, args.channels, args.hidden, args.out_gain, sw, mix)
        config = {"arch": "knob", "n_knobs": n_knobs, "channels": args.channels, "hidden": args.hidden,
                  "out_gain": args.out_gain, **({"switch_bases": sw} if sw else {}), **({"mix": mix} if mix else {})}
    else:
        net, config = M.build(n_knobs, args.channels, film=args.film or None)
    if args.init is not None:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        if init["config"] != config:
            raise SystemExit(f"--init checkpoint architecture {init['config']} != {config}")
        net.load_state_dict(init["state_dict"])
        log(f"warm start from {args.init}")
    net = net.to(args.device).train()
    log(f"{'snapshot' if meta.get('snapshot') is not None else 'parametric'}: {len(ys)} settings, "
        f"{n_knobs} knobs, {sum(p.numel() for p in net.parameters())} params, rf={net.receptive_field}")

    sampler = Sampler(x, ys, knobs, net.receptive_field, args.seg, args.seed, args.train_seconds,
                      args.chunk_seconds, sr, args.rotate, getattr(args, "excerpts", "even"))
    if sampler.chunks:
        log(f"short capture signal: {len(sampler.chunks)} x {args.chunk_seconds} s excerpts "
            f"= {len(sampler.chunks) * args.chunk_seconds:.0f} s per setting")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=3.17e-7)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(args.lr_final / args.lr) ** (1 / args.steps))
    mrstft = MultiResolutionSTFTLoss().to(args.device)

    meta = {
        **meta,
        "channels": args.channels,
        "film": args.film,
        "arch": args.arch,
        "sample_rate": sr,
        "latency": 0,
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    def _train_region(y):
        return np.asarray(y[M.V3_TRAIN_START : len(y) - M.V3_VALIDATE_LEN], dtype=np.float32)

    energy = torch.tensor([float(np.mean(np.square(_train_region(y)))) for y in ys],
                          device=args.device).clamp_min(M.ESR_FLOOR)
    pe_energy = None
    if getattr(args, "pre_emph_weight", 0.0):
        c = args.pre_emph_coef

        def _pe(y):
            y = _train_region(y)
            return float(np.mean(np.square(y[1:] - c * y[:-1])))
        pe_energy = torch.tensor([_pe(y) for y in ys], device=args.device).clamp_min(M.ESR_FLOOR)
    log_rms = 0.5 * torch.log(energy)
    shape_w = (energy / 1e-7).clamp(max=1.0)
    best, t0, history = float("inf"), time.time(), []
    ckpt = args.out.with_suffix(".ckpt.pt")
    start = 1

    def save_checkpoint(step: int) -> None:
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": sampler.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "step": step, "best": best, "history": history}, tmp)
        tmp.replace(ckpt)

    if args.checkpoint and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        sampler.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        start, best, history = state["step"] + 1, state["best"], state["history"]
        log(f"resumed from {ckpt} at step {start - 1}")
    for step in range(start, args.steps + 1):
        xa, ka, ya, idx = sampler.batch(args.batch)
        xin = M.with_knobs(torch.from_numpy(xa), torch.from_numpy(ka)).to(args.device)
        target = torch.from_numpy(ya).to(args.device)
        level_fit = args.arch == "knob" and getattr(net, "out_gain", False)
        # Teacher-force the level early on, then train end-to-end so ESR also corrects level errors
        level_forced = level_fit and step <= args.force_level_frac * args.steps
        pred = (net(xin, gain_log=log_rms[idx]) if level_forced else net(xin))[:, 0]
        if args.loss in ("esr", "logesr"):
            # Normalize by each setting's overall energy, not the window's: windows over the
            # signal's near-silent gaps would otherwise blow up the loss and teach silence.
            per = torch.mean((pred - target) ** 2, dim=1) / energy[idx]
            if level_forced:
                # Settings far below -70 dBFS (output knob near 0) carry little shape information
                per = per * shape_w[idx]
            # logesr: mean log-ESR (= mean null dB): every setting counts by its relative error, so
            # clean settings keep improving instead of the worst (often unfittable) ones dominating
            loss = torch.mean(torch.log(per + 1e-4)) if args.loss == "logesr" else torch.mean(per)
        else:
            loss = torch.mean((pred - target) ** 2)
        if args.mrstft_weight:
            loss = loss + args.mrstft_weight * mrstft(pred[:, None], target[:, None])
        if getattr(args, "pre_emph_weight", 0.0):
            c = args.pre_emph_coef
            dp, dt = pred[:, 1:] - c * pred[:, :-1], target[:, 1:] - c * target[:, :-1]
            loss = loss + args.pre_emph_weight * torch.mean(torch.mean((dp - dt) ** 2, dim=1) / pe_energy[idx])
        if level_fit:
            # Fit the knob -> output level map (gain_log) to the measured levels: log-domain MSE
            _, _, _, a_pred, _ = net.film(xin[:, 1:, 0])
            loss = loss + args.level_weight * torch.mean((a_pred - log_rms[idx]) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % args.val_every == 0 or step == args.steps:
            try:
                check_system_disk()
            except LowDiskSpaceError:
                # The step just taken is checkpointed (not its validation) so a resume loses nothing
                if args.checkpoint and step < args.steps:
                    save_checkpoint(step)
                raise
            esrs = validate(net, x, ys, knobs, args.device)
            if args.device == "mps":
                torch.mps.empty_cache()
            mean = float(np.mean(esrs))
            history.append({"step": step, "val_esr_mean": mean, "val_esr_max": float(np.max(esrs))})
            tag = ""
            if mean < best:
                best, tag = mean, " *"
                M.save(args.out, net, config, {**meta, "step": step, "val_esr_mean": mean, "history": history,
                                               "val_esr_per_setting": [float(e) for e in esrs],
                                               "settings": knobs.tolist()})
            log(f"step {step}/{args.steps} loss {loss.item():.5f} val ESR mean {mean:.5f} "
                f"max {np.max(esrs):.5f} lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s){tag}")
            if args.checkpoint and step < args.steps:
                save_checkpoint(step)
        if on_progress is not None:
            done = step - start + 1
            on_progress({"step": step, "steps": args.steps,
                         "val_esr": history[-1]["val_esr_mean"] if history else None,
                         "eta_s": (time.time() - t0) / done * (args.steps - step)})
        if should_stop is not None and step < args.steps and should_stop():
            if args.checkpoint:
                save_checkpoint(step)
            log(f"stopped at step {step}/{args.steps}")
            return False
    if args.checkpoint and ckpt.exists():
        ckpt.unlink()
    log(f"Done. best val ESR {best:.5f} -> {args.out}")
    return True


if __name__ == "__main__":
    main()

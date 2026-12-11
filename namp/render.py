"""Render the NAM capture signal through a plugin at many knob settings.

Knob values are normalized 0..1 (the plugin's raw parameter value), which is
what a parametric model is conditioned on.

Usage:
  python -m namp.render targets/dm_rat.json --grid 5 --out data/renders/dm_rat/grid5
  python -m namp.render targets/dm_rat.json --random 40 --seed 0 --out data/renders/dm_rat/train40
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import load_plugin

DEFAULT_INPUT = Path("data/signals/nam_v3_input.wav")


def load_target(path: str | Path) -> dict:
    """Read a target JSON (targets/*.json): plugin path, fixed parameters, knobs to model."""
    return json.loads(Path(path).read_text())


def open_plugin(target: dict):
    """Load the target's plugin with pedalboard; raises KeyError if a named parameter is missing."""
    plugin = load_plugin(target["plugin"])
    params = plugin.parameters
    missing = [p for p in [*target["fixed"], *(k["param"] for k in target["knobs"])] if p not in params]
    if missing:
        raise KeyError(f"Plugin has no parameters named {missing}")
    return plugin


def apply_settings(plugin, target: dict, knob_values: list[float]) -> None:
    """Set the fixed parameters and the knobs (raw 0..1 values, in target order)."""
    for name, raw in target["fixed"].items():
        plugin.parameters[name].raw_value = float(raw)
    for knob, value in zip(target["knobs"], knob_values):
        plugin.parameters[knob["param"]].raw_value = float(value)


def render_one(plugin, target: dict, knob_values: list[float], x: np.ndarray, sr: int) -> np.ndarray:
    """Render mono signal x through the plugin at one setting (from a reset state)."""
    apply_settings(plugin, target, knob_values)
    plugin.reset()
    # Most guitar plugins are stereo-in; feed the mono signal to both channels, keep the left output.
    y = plugin(np.stack([x, x]).astype(np.float32), sr, reset=True)
    return y[0] if y.ndim == 2 else y


def grid_points(n_knobs: int, per_knob: int) -> list[list[float]]:
    """Full grid with per_knob evenly spaced values (0..1) on every knob."""
    axis = np.linspace(0.0, 1.0, per_knob)
    return [list(map(float, p)) for p in itertools.product(axis, repeat=n_knobs)]


def is_switch(knob: dict) -> bool:
    """True for a target knob declared as {"type": "switch"}."""
    return knob.get("type") == "switch"


def random_points(knobs: list[dict] | int, count: int, seed: int) -> list[list[float]]:
    """Latin hypercube over continuous knobs; switches get balanced 0/1 values."""
    if isinstance(knobs, int):
        knobs = [{} for _ in range(knobs)]
    rng = np.random.default_rng(seed)
    cols = []
    for k in knobs:
        if is_switch(k):
            cols.append(rng.permutation(np.arange(count) % 2).astype(float))
        else:
            cols.append((rng.permutation(count) + rng.random(count)) / count)
    return [list(map(float, row)) for row in np.stack(cols, axis=1)]


def _worker(args):
    target_path, input_path, out, jobs = args
    target = load_target(target_path)
    x, sr = sf.read(input_path, dtype="float32")
    plugin = open_plugin(target)
    done = []
    for i, values in jobs:
        y = render_one(plugin, target, values, x, sr)
        if not np.isfinite(y).all():
            raise RuntimeError(f"Non-finite output at {values}")
        fname = f"{i:05d}.wav"
        sf.write(Path(out) / fname, y, sr, subtype="FLOAT")
        done.append({"file": fname, "knobs": values, "peak": float(np.abs(y).max())})
    return done


def render_points(target_path: str, input_path: str, out: Path, points: list[list[float]], workers: int) -> list[dict]:
    """Render points in parallel processes (each opens its own plugin instance)."""
    from concurrent.futures import ProcessPoolExecutor

    jobs = list(enumerate(points))
    chunks = [jobs[w::workers] for w in range(workers) if jobs[w::workers]]
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        parts = ex.map(_worker, [(target_path, input_path, str(out), c) for c in chunks])
        results = [r for part in parts for r in part]
    return sorted(results, key=lambda r: r["file"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grid", type=int, help="points per knob on a full grid")
    mode.add_argument("--random", type=int, help="number of Latin-hypercube settings")
    mode.add_argument("--points", help='explicit settings as JSON, e.g. "[[1,0.5,0.5],[0.9,0.5,0.5]]"')
    mode.add_argument("--points-file", help="JSON file with a list of settings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="render only the first N settings (smoke test)")
    ap.add_argument("--workers", type=int, default=1, help="parallel render processes")
    args = ap.parse_args()

    target = load_target(args.target)
    x, sr = sf.read(args.input, dtype="float32")
    if sr != target["sample_rate"]:
        raise ValueError(f"Input is {sr} Hz, target expects {target['sample_rate']} Hz")

    n = len(target["knobs"])
    if args.points or args.points_file:
        raw = json.loads(args.points) if args.points else json.loads(Path(args.points_file).read_text())
        points = [list(map(float, p)) for p in raw]
        if any(len(p) != n for p in points):
            raise ValueError(f"Each point needs {n} knob values")
    elif args.grid:
        points = grid_points(n, args.grid)
    else:
        points = random_points(target["knobs"], args.random, args.seed)
    if args.limit:
        points = points[: args.limit]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plugin = open_plugin(target)

    manifest = {
        "target": target["name"],
        "input": str(Path(args.input).resolve()),
        "sample_rate": sr,
        "knobs": [k["name"] for k in target["knobs"]],
        "sampling": ({"points": len(points)} if (args.points or args.points_file) else
                     {"grid": args.grid} if args.grid else {"random": args.random, "seed": args.seed}),
        "renders": [],
    }
    manifest["switches"] = [k["name"] for k in target["knobs"] if is_switch(k)]
    t0 = time.time()
    if args.workers > 1:
        manifest["renders"] = render_points(args.target, args.input, out, points, args.workers)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print(f"Done: {len(points)} renders in {time.time() - t0:.0f}s with {args.workers} workers -> {out}")
        return
    for i, values in enumerate(points):
        fname = f"{i:05d}.wav"
        y = render_one(plugin, target, values, x, sr)
        if not np.isfinite(y).all():
            raise RuntimeError(f"Non-finite output at {values}")
        sf.write(out / fname, y, sr, subtype="PCM_24")
        manifest["renders"].append({"file": fname, "knobs": values, "peak": float(np.abs(y).max())})
        print(f"[{i + 1}/{len(points)}] {dict(zip(manifest['knobs'], [round(v, 3) for v in values]))} "
              f"peak={np.abs(y).max():.3f} ({time.time() - t0:.0f}s)", flush=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Done: {len(points)} renders in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()

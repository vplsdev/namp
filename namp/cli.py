"""The `namp` command: inspect, bake and play `.namp` files.

    namp info amp.namp
    namp bake amp.namp out.nam gain=0.7 bright=1     # plain .nam at one setting
    namp render amp.namp di.wav out.wav gain=0.7     # process a 48 kHz WAV (needs the train extra)

`info` and `bake` need numpy only. Without the `train` extra, `bake` writes the .nam without
loudness/gain metadata (they are measured with NAM).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .format import SAMPLE_RATE, describe, read, to_nam


def _parse_settings(items: list[str]) -> dict[str, float]:
    settings = {}
    for item in items:
        cid, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"settings are id=value, got {item!r}")
        v = float(value)
        settings[cid] = int(v) if v.is_integer() else v
    return settings


def _render(doc: dict, settings: dict, src: Path, dst: Path) -> None:
    try:
        import soundfile as sf
        import torch
        from nam.models import init_from_nam
    except ImportError:
        raise SystemExit("error: `namp render` needs the train extra (pip install 'namp[train]')") from None
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    if sr != doc.get("sample_rate", SAMPLE_RATE):
        raise ValueError(f"{src} is {sr} Hz; the model expects {doc.get('sample_rate', SAMPLE_RATE)} Hz")
    model = init_from_nam(to_nam(doc, settings, level_metadata=False)).eval()
    with torch.no_grad():
        y = model(torch.from_numpy(x[:, 0].copy())).numpy()
    sf.write(dst, y, sr, subtype="FLOAT")
    print(f"wrote {dst} ({len(y) / sr:.1f} s, peak {abs(y).max():.3f})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="namp", description="Inspect, bake and play .namp files.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info", help="validate the file and list its controls and variants")
    p.add_argument("namp", type=Path)
    p = sub.add_parser("bake", help="write a plain .nam at one setting (missing controls: defaults)")
    p.add_argument("namp", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("settings", nargs="*", metavar="id=value")
    p = sub.add_parser("render", help="process a mono WAV through the model at one setting")
    p.add_argument("namp", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("settings", nargs="*", metavar="id=value")
    args = ap.parse_args(argv)
    try:
        doc = read(args.namp)
        if args.cmd == "info":
            print(describe(doc))
        elif args.cmd == "bake":
            plain = to_nam(doc, _parse_settings(args.settings))
            args.out.write_text(json.dumps(plain))
            levels = "" if "loudness" in plain["metadata"] else " (no loudness metadata: needs the train extra)"
            print(f"wrote {args.out}{levels}")
        else:
            _render(doc, _parse_settings(args.settings), args.input, args.out)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()

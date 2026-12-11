"""Score models against a ground-truth grid on the held-out last 9 s of the v3 signal.

A parametric model is scored at every grid setting. A snapshot model is scored
only at the setting it was trained on (that is all it can represent).

Usage:
  python -m namp.eval data/renders/dm_rat/grid5 data/models/*.pt --out data/results/rat.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from . import model as M
from .train import cached_render, default_device, filter_where, resolve_input


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", type=Path)
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--where", help="score only settings matching e.g. \"pull=1,input=1\"")
    args = ap.parse_args()

    manifest = json.loads((args.grid / "manifest.json").read_text())
    if args.where:
        manifest["renders"] = filter_where(manifest["renders"], manifest["knobs"], args.where)
    x, _ = sf.read(resolve_input(manifest["input"]), dtype="float32")
    xv = x[-M.V3_VALIDATE_LEN :]

    def target(r):
        wav = args.grid / r["file"]
        if not wav.exists():  # portable bundle: float16 cache only
            return np.asarray(cached_render(wav)[-M.V3_VALIDATE_LEN :], dtype=np.float32)
        return sf.read(wav, dtype="float32", start=len(x) - M.V3_VALIDATE_LEN)[0]

    def score(knobs, pred, tgt):
        return {"knobs": knobs, "esr": M.esr(pred, tgt), "spec_db": M.spec_db(pred, tgt), "hf_db": M.band_db(pred, tgt)}

    results = {}
    for path in args.models:
        net, meta = M.load(path, args.device)
        if meta["snapshot"] is not None:
            sk = meta["snapshot"]["knobs"]
            r = next(r for r in manifest["renders"] if np.allclose(r["knobs"], sk))
            rows = [score(r["knobs"], M.predict(net, xv, [], args.device), target(r))]
        else:
            rows = [score(r["knobs"], M.predict(net, xv, r["knobs"], args.device), target(r))
                    for r in manifest["renders"]]
        e = np.array([row["esr"] for row in rows])
        summary = {"n": len(e), "mean": float(e.mean()), "median": float(np.median(e)),
                   "p90": float(np.percentile(e, 90)), "max": float(e.max()),
                   "worst_knobs": rows[int(e.argmax())]["knobs"]}
        sd = np.array([row["spec_db"] for row in rows])
        summary.update({"spec_db_median": float(np.median(sd)), "spec_db_p90": float(np.percentile(sd, 90)),
                        "spec_db_max": float(sd.max())})
        hf = np.array([row["hf_db"] for row in rows])
        summary.update({"hf_db_median": float(np.median(hf)), "hf_db_abs_median": float(np.median(np.abs(hf)))})
        results[path.name] = {"meta": {k: meta[k] for k in ("knobs", "snapshot", "channels", "step", "renders")},
                              "summary": summary, "rows": rows}
        print(f"{path.name:32s} n={summary['n']:3d} mean={summary['mean']:.5f} median={summary['median']:.5f} "
              f"p90={summary['p90']:.5f} max={summary['max']:.5f} spec_dB median={summary['spec_db_median']:.2f} "
              f"p90={summary['spec_db_p90']:.2f} worst@{np.round(summary['worst_knobs'], 2).tolist()}",
              flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

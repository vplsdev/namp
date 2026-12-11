"""Reference implementation of the `.namp` parametric capture format (see FORMAT.md).

Needs numpy only. A `.namp` file is a NAM A2 `.nam` document whose top-level weights are the model
baked at the default control positions, plus `metadata.parametric`: the controls, and one or more
variants that each bake A2 weights for any control setting.

    doc = namp.read("amp.namp")                              # load + validate (ValueError if invalid)
    weights = namp.bake_doc(doc, {"gain": 0.7, "bright": 1})  # flat A2 weight stream (float32)
    plain = namp.to_nam(doc, {"gain": 0.7})                   # a plain .nam document at that setting

`bake_flat()` is the bake that players reproduce, written against the flat A2 weight stream so the
layout is explicit (`a2_layout()`).
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION_1_0 = "1.0.0"
FORMAT_VERSION_1_1 = "1.1.0"  # adds optional conditioning.mix (knob-driven weight mixing)
READER_VERSION = (1, 1)  # newest MAJOR.MINOR this reader implements; newer minors are refused
CONTROL_TYPES = ("knob", "switch", "selector")
MLP_ACTIVATIONS = ("gelu", None)
ID_PATTERN = re.compile(r"[a-z0-9_]+")
SAMPLE_RATE = 48_000

# The A2 configurations a .namp may use: A2 Lite (3 channels) and A2 Full (8 channels), exactly as
# NeuralAmpModelerCore's A2 detector (nam::wavenet::a2_fast::is_a2_shape) accepts them.
A2_CHANNELS = (3, 8)
A2_KERNEL_SIZES = (6,) * 14 + (15, 15) + (6,) * 7
A2_DILATIONS = (1, 3, 7, 17, 41, 101, 239) * 2 + (1, 13) + (1, 3, 7, 17, 41, 101, 239)
A2_HEAD_KERNEL = 16
A2_LEAKY_SLOPE = 0.01
A2_FILM_KEYS = ("conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
                "activation_pre_film", "activation_post_film", "layer1x1_post_film", "head1x1_post_film")

Doc = dict[str, Any]


# ---------------------------------------------------------------------------------------------
# The A2 weight stream
# ---------------------------------------------------------------------------------------------

def check_a2_config(config: dict) -> int:
    """Raise ValueError unless `config` is an A2 Lite or A2 Full WaveNet config (FORMAT.md 2.4).

    Returns the channel count. Mirrors NeuralAmpModelerCore's `is_a2_shape`."""

    def fail(why: str):
        raise ValueError(f"config is not A2 Lite or A2 Full (FORMAT.md 2.4): {why}")

    if not isinstance(config, dict):
        fail("no config object")
    layers = config.get("layers")
    if not isinstance(layers, list) or len(layers) != 1:
        fail("needs exactly one layer array")
    if config.get("head") is not None:
        fail("post-stack head")
    if config.get("condition_dsp") is not None:
        fail("condition_dsp")
    if not _is_number(config.get("head_scale")):
        fail("head_scale missing")
    if config.get("in_channels", 1) != 1:
        fail("in_channels != 1")
    la = layers[0]
    if not isinstance(la, dict):
        fail("layer array is not an object")
    if la.get("input_size") != 1 or la.get("condition_size") != 1:
        fail("input_size and condition_size must be 1")
    c = la.get("channels")
    if c not in A2_CHANNELS or la.get("bottleneck") != c:
        fail(f"channels must be 3 or 8 and equal to bottleneck (got {c}, {la.get('bottleneck')})")
    if list(la.get("kernel_sizes") or []) != list(A2_KERNEL_SIZES):
        fail("kernel_sizes differ from A2")
    if list(la.get("dilations") or []) != list(A2_DILATIONS):
        fail("dilations differ from A2")
    act = la.get("activation")
    if not isinstance(act, list) or len(act) != len(A2_KERNEL_SIZES) or not all(
            isinstance(a, dict) and a.get("type") == "LeakyReLU"
            and _is_number(a.get("negative_slope")) and abs(a["negative_slope"] - A2_LEAKY_SLOPE) < 1e-6
            for a in act):
        fail("activation must be LeakyReLU(0.01) in every layer")
    gm = la.get("gating_mode")
    if gm is not None and (not isinstance(gm, list) or len(gm) != len(A2_KERNEL_SIZES)
                           or any(g != "none" for g in gm)):
        fail("gating")
    if la.get("gated") is True:
        fail("gating")
    sa = la.get("secondary_activation")
    if sa is not None and (not isinstance(sa, list) or len(sa) != len(A2_KERNEL_SIZES)
                           or any(s is not None for s in sa)):
        fail("secondary activation")
    if isinstance(la.get("head1x1"), dict) and la["head1x1"].get("active", False):
        fail("head1x1")
    l1 = la.get("layer1x1")
    if not isinstance(l1, dict) or not l1.get("active", False) or l1.get("groups", 1) != 1:
        fail("layer1x1 must be active with groups 1")
    head = la.get("head")
    if (not isinstance(head, dict) or head.get("out_channels") != 1 or head.get("kernel_size") != A2_HEAD_KERNEL
            or head.get("head_dilation", 1) != 1 or not head.get("bias", False)):
        fail("layer head must be out_channels 1, kernel_size 16, bias")
    for k in A2_FILM_KEYS:
        if isinstance(la.get(k), dict) and la[k].get("active", False):
            fail("FiLM")
    if la.get("groups_input", 1) != 1 or la.get("groups_input_mixin", 1) != 1:
        fail("grouped convolutions")
    if la.get("slimmable") is not None:
        fail("slimmable")
    return c


def a2_layout(config: dict) -> dict:
    """Offsets of the foldable parts of an A2 weight stream (NAM `WaveNet._export_weights` order).

    Raises ValueError for configs other than A2 Lite and A2 Full (`check_a2_config`)."""
    c = check_a2_config(config)
    head_kernel = A2_HEAD_KERNEL
    pos = c  # rechannel 1 -> C, no bias
    layers = []
    for k in A2_KERNEL_SIZES:
        conv_w = pos
        pos += c * c * k
        conv_b = pos
        pos += c
        mixin_w = pos
        pos += c
        l1x1_w = pos
        pos += c * c
        l1x1_b = pos
        pos += c
        layers.append({"k": k, "conv_w": conv_w, "conv_b": conv_b, "mixin_w": mixin_w,
                       "l1x1_w": l1x1_w, "l1x1_b": l1x1_b})
    head_w = pos
    pos += c * head_kernel
    head_b = pos
    pos += 1
    pos += 1  # head_scale (not baked)
    return {"channels": c, "layers": layers, "head_w": head_w, "head_b": head_b, "head_kernel": head_kernel,
            "length": pos}


# ---------------------------------------------------------------------------------------------
# Baking (the part a player implements)
# ---------------------------------------------------------------------------------------------

_erf = np.vectorize(math.erf, otypes=[np.float64])


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def mlp_forward(mlp: list[dict], inputs) -> np.ndarray:
    """Run a `.namp` MLP (list of {in, out, activation, weight, bias}) in float64."""
    h = np.asarray(inputs, dtype=np.float64)
    for layer in mlp:
        w = np.asarray(layer["weight"], dtype=np.float64).reshape(layer["out"], layer["in"])
        h = w @ h + np.asarray(layer["bias"], dtype=np.float64)
        if layer["activation"] == "gelu":
            h = _gelu(h)
        elif layer["activation"] is not None:
            raise ValueError(f"unknown MLP activation {layer['activation']!r}")
    return h


def bake_flat(base: np.ndarray, layout: dict, mlp: list[dict], knobs, mix: dict | None = None) -> np.ndarray:
    """Bake one variant: base weight stream + input values (in `inputs` order) -> A2 weight stream.

    mix (optional, format 1.1): {"mlp": [...], "deltas": [M][len(base)]}. The inputs first move the
    weights themselves, w = base + sum_m c_m(inputs) * deltas[m]; the FiLM folding then reads w."""
    c = layout["channels"]
    n = len(layout["layers"])
    kh = layout["head_kernel"]
    raw = mlp_forward(mlp, knobs)
    if len(raw) not in (3 * n * c, 3 * n * c + 2):
        raise ValueError(f"MLP has {len(raw)} outputs; expected {3 * n * c} or {3 * n * c + 2}")
    out = raw[: 3 * n * c].reshape(3, n, c)
    s1, t1, t2 = 1.0 + out[0], out[1], out[2]
    gain = math.exp(raw[3 * n * c]) * raw[3 * n * c + 1] if len(raw) > 3 * n * c else 1.0
    w = np.array(base, dtype=np.float64)
    if len(w) != layout["length"]:
        raise ValueError(f"base_weights has {len(w)} values; the A2 config needs {layout['length']}")
    if mix:
        w = w + mlp_forward(mix["mlp"], knobs) @ np.asarray(mix["deltas"], dtype=np.float64)
    t2_total = np.zeros(c)
    for j, L in enumerate(layout["layers"]):
        k = L["k"]
        conv = w[L["conv_w"] : L["conv_w"] + c * c * k].reshape(c, c * k)  # rows = out channel
        conv *= s1[j][:, None]
        w[L["conv_b"] : L["conv_b"] + c] = s1[j] * w[L["conv_b"] : L["conv_b"] + c] + t1[j]
        w[L["mixin_w"] : L["mixin_w"] + c] *= s1[j]
        l1 = w[L["l1x1_w"] : L["l1x1_w"] + c * c].reshape(c, c)
        w[L["l1x1_b"] : L["l1x1_b"] + c] += l1 @ t2[j]
        t2_total += t2[j]
    head = w[layout["head_w"] : layout["head_w"] + c * kh].reshape(c, kh)
    w[layout["head_b"]] += head.sum(axis=1) @ t2_total
    w[layout["head_w"] : layout["head_w"] + c * kh] *= gain
    w[layout["head_b"]] *= gain
    return w.astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Reading and validation
# ---------------------------------------------------------------------------------------------

def load(path: str | Path) -> Doc:
    """Read a `.namp` (or `.nam`) JSON document without validating it (see `read`)."""
    return json.loads(Path(path).read_text())


def read(path: str | Path) -> Doc:
    """Read and validate a `.namp` file (FORMAT.md section 3). Raises ValueError if it is invalid."""
    doc = load(path)
    validate(doc)
    return doc


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def parse_version(v) -> tuple[int, int, int]:
    """`MAJOR.MINOR.PATCH` -> (major, minor, patch); ValueError if malformed."""
    parts = str(v).split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"format_version {v!r} is not MAJOR.MINOR.PATCH")
    return int(parts[0]), int(parts[1]), int(parts[2])


def positions(control: dict) -> int:
    """Number of positions of a switch (2) or selector; 0 for a knob."""
    return {"knob": 0, "switch": 2}.get(control["type"], control.get("positions", 0))


def _check_control(c, seen: set) -> None:
    if not isinstance(c, dict):
        raise ValueError("every control must be an object")
    cid = c.get("id")
    if not isinstance(cid, str) or not ID_PATTERN.fullmatch(cid):
        raise ValueError(f"control id {cid!r} must match [a-z0-9_]+")
    if cid in seen:
        raise ValueError(f"control ids must be unique: {cid!r} appears twice")
    seen.add(cid)
    if not isinstance(c.get("name"), str):
        raise ValueError(f"control {cid}: name must be a string")
    if c.get("type") not in CONTROL_TYPES:
        raise ValueError(f"control {cid}: unknown type {c.get('type')!r} (known: {', '.join(CONTROL_TYPES)})")
    if c["type"] == "selector" and not (_is_int(c.get("positions")) and c["positions"] >= 2):
        raise ValueError(f"selector {cid} needs an integer positions >= 2")
    d = c.get("default")
    if c["type"] == "knob":
        if not (_is_number(d) and 0.0 <= d <= 1.0):
            raise ValueError(f"knob {cid}: default must be a number in 0..1, got {d!r}")
    else:
        n = positions(c)
        if not (_is_int(d) and 0 <= d < n):
            raise ValueError(f"{c['type']} {cid}: default must be a position 0..{n - 1}, got {d!r}")
    display = c.get("display")
    if display is not None and not isinstance(display, dict):
        raise ValueError(f"control {cid}: display must be an object")
    labels = (display or {}).get("labels")
    if labels is not None and c["type"] != "knob":
        if not isinstance(labels, list) or len(labels) != positions(c) or not all(isinstance(x, str) for x in labels):
            raise ValueError(f"control {cid}: display.labels must be {positions(c)} strings, one per position")


def _check_mlp(mlp, n_in: int, what: str) -> int:
    """Validate a list of dense layers taking n_in inputs; returns the output width."""
    if not isinstance(mlp, list) or not mlp:
        raise ValueError(f"{what}: must be a non-empty list of layers")
    width = n_in
    for i, layer in enumerate(mlp):
        if not isinstance(layer, dict):
            raise ValueError(f"{what} layer {i}: not an object")
        if "activation" not in layer:
            raise ValueError(f"{what} layer {i}: `activation` is required (\"gelu\" or null)")
        if layer["activation"] not in MLP_ACTIVATIONS:
            raise ValueError(f"{what} layer {i}: unknown activation {layer['activation']!r} (known: \"gelu\", null)")
        n, m = layer.get("in"), layer.get("out")
        if not (_is_int(n) and _is_int(m) and n > 0 and m > 0):
            raise ValueError(f"{what} layer {i}: `in` and `out` must be positive integers")
        if n != width:
            raise ValueError(f"{what} layer {i}: takes {n} inputs, but {width} are fed to it")
        w, b = layer.get("weight"), layer.get("bias")
        if not isinstance(w, list) or len(w) != n * m or not isinstance(b, list) or len(b) != m:
            raise ValueError(f"{what} layer {i}: weight must have in x out = {n * m} values and bias {m}")
        width = m
    return width


def validate(doc: Doc) -> tuple[list[dict], list[dict]]:
    """Check a `.namp` document against FORMAT.md section 3; returns (controls, variants).

    Raises ValueError for anything a reader must refuse, including a format_version newer than
    this reader implements (READER_VERSION)."""
    par = doc.get("metadata", {}).get("parametric") if isinstance(doc.get("metadata"), dict) else None
    if not isinstance(par, dict) or "format_version" not in par:
        raise ValueError("not a .namp document: no metadata.parametric.format_version")
    major, minor, _ = parse_version(par["format_version"])
    if major != READER_VERSION[0] or minor > READER_VERSION[1]:
        raise ValueError(f"unsupported .namp format_version {par['format_version']} "
                         f"(this reader implements 1.0 to {READER_VERSION[0]}.{READER_VERSION[1]})")
    if doc.get("architecture") != "WaveNet":
        raise ValueError("architecture must be WaveNet")
    layout = a2_layout(doc.get("config"))
    filmsize = 3 * len(layout["layers"]) * layout["channels"]
    if not isinstance(doc.get("weights"), list) or len(doc["weights"]) != layout["length"]:
        raise ValueError(f"weights must have {layout['length']} values for this A2 config")

    controls = par.get("controls")
    if not isinstance(controls, list):
        raise ValueError("metadata.parametric.controls must be a list")
    seen: set = set()
    for c in controls:
        _check_control(c, seen)
    by_id = {c["id"]: c for c in controls}

    variants = par.get("variants")
    if not isinstance(variants, list) or not variants:
        raise ValueError("metadata.parametric.variants must be a non-empty list")
    for vi, v in enumerate(variants):
        if not isinstance(v, dict):
            raise ValueError(f"variant {vi}: not an object")
        when = v.get("when")
        if not isinstance(when, dict):
            raise ValueError(f"variant {vi}: `when` must be an object")
        for cid, pos in when.items():
            c = by_id.get(cid)
            if c is None or c["type"] == "knob":
                raise ValueError(f"variant {vi} when: {cid!r} is not a switch or selector of this file")
            if not (_is_int(pos) and 0 <= pos < positions(c)):
                raise ValueError(f"variant {vi} when: {cid}={pos!r} is not a position of {cid} "
                                 f"(0..{positions(c) - 1})")
        inputs = v.get("inputs")
        if not isinstance(inputs, list) or not inputs:
            raise ValueError(f"variant {vi}: `inputs` must be a non-empty list")
        if len(set(inputs)) != len(inputs):
            raise ValueError(f"variant {vi}: `inputs` lists a control twice")
        for cid in inputs:
            if by_id.get(cid, {}).get("type") not in ("knob", "switch"):
                raise ValueError(f"variant {vi} input {cid!r} is not a knob or switch of this file "
                                 "(selectors select variants; they are never MLP inputs)")
        cond = v.get("conditioning")
        if not isinstance(cond, dict):
            raise ValueError(f"variant {vi}: no conditioning")
        if cond.get("type") != "a2_film_mlp":
            raise ValueError(f"variant {vi}: conditioning type {cond.get('type')!r} is not supported "
                             "(this reader: 'a2_film_mlp')")
        if not isinstance(cond.get("base_weights"), list) or len(cond["base_weights"]) != layout["length"]:
            raise ValueError(f"variant {vi}: base_weights must have {layout['length']} values (the shared A2 config)")
        out = _check_mlp(cond.get("mlp"), len(inputs), f"variant {vi} mlp")
        if out not in (filmsize, filmsize + 2):
            raise ValueError(f"variant {vi} mlp: {out} outputs; expected {filmsize} or {filmsize + 2}")
        if "mix" in cond:
            if minor < 1:
                raise ValueError(f"variant {vi}: conditioning.mix needs format_version 1.1 or later")
            mix = cond["mix"]
            if not isinstance(mix, dict):
                raise ValueError(f"variant {vi}: mix must be an object")
            m = _check_mlp(mix.get("mlp"), len(inputs), f"variant {vi} mix.mlp")
            deltas = mix.get("deltas")
            if not isinstance(deltas, list) or len(deltas) != m:
                raise ValueError(f"variant {vi}: mix.mlp has {m} outputs, so mix.deltas needs {m} entries")
            if any(not isinstance(d, list) or len(d) != layout["length"] for d in deltas):
                raise ValueError(f"variant {vi}: every mix delta must have {layout['length']} values")

    defaults = {c["id"]: c["default"] for c in controls}
    if select_variant(variants, defaults) is None:
        raise ValueError(f"no variant covers the default positions {defaults}")
    return controls, variants


read_variants = validate  # (controls, variants) of a valid document


def select_variant(variants: list[dict], values: dict) -> dict | None:
    """The first variant whose `when` matches the control values, or None (FORMAT.md 2.2)."""
    return next((v for v in variants if all(values.get(k) == x for k, x in v.get("when", {}).items())), None)


def resolve_settings(controls: list[dict], settings: dict | None) -> dict:
    """{id: value} for every control: settings over defaults; knobs clamped to 0..1.

    Raises ValueError for unknown ids and for switch/selector values that are not positions."""
    by_id = {c["id"]: c for c in controls}
    unknown = sorted(set(settings or {}) - set(by_id))
    if unknown:
        raise ValueError(f"unknown controls {unknown}; this file has {sorted(by_id)}")
    vals = {c["id"]: c["default"] for c in controls}
    for cid, x in (settings or {}).items():
        c = by_id[cid]
        if c["type"] == "knob":
            vals[cid] = min(1.0, max(0.0, float(x)))
        else:
            if not (_is_number(x) and float(x).is_integer() and 0 <= x < positions(c)):
                raise ValueError(f"{cid}={x!r} is not a position of {c['type']} {cid} (0..{positions(c) - 1})")
            vals[cid] = int(x)
    return vals


def bake_doc(doc: Doc, settings: dict | None = None) -> np.ndarray:
    """Reference bake for a .namp: settings = {control id: value} (missing -> default).

    Picks the variant whose `when` matches the switches and selectors, clamps knob inputs to 0..1
    and folds them into its base weights. Returns the flat A2 weight stream (float32)."""
    controls, variants = validate(doc)
    vals = resolve_settings(controls, settings)
    variant = select_variant(variants, vals)
    if variant is None:
        raise ValueError(f"no variant covers {vals}")
    cond = variant["conditioning"]
    inputs = [float(vals[i]) for i in variant["inputs"]]
    return bake_flat(np.array(cond["base_weights"]), a2_layout(doc["config"]), cond["mlp"], inputs, cond.get("mix"))


def to_nam(doc: Doc, settings: dict | None = None, level_metadata: bool = True) -> Doc:
    """A plain NAM `.nam` document of the model at one setting (playable by any A2 player).

    The `.namp`'s metadata `loudness` and `gain` describe the default setting, so they are not
    copied. With `level_metadata` and the `train` extra installed (NAM), they are measured again
    for the baked weights, as NAM's own exporter does; otherwise the plain file has neither."""
    out = {k: v for k, v in doc.items() if k != "weights"}
    out["metadata"] = {k: v for k, v in doc.get("metadata", {}).items() if k not in ("parametric", "loudness", "gain")}
    out["weights"] = [float(x) for x in bake_doc(doc, settings)]
    if level_metadata:
        try:
            from .export import level_metadata as measure
        except ImportError:  # numpy-only install
            return out
        out["metadata"].update(measure(out))
    return out


# ---------------------------------------------------------------------------------------------
# Merging per-position captures
# ---------------------------------------------------------------------------------------------

def merge_by_switch(docs: list[Doc], control: dict) -> Doc:
    """One .namp from per-position captures of a switch or selector (e.g. an amp's channels).

    docs[i] is the capture made with the control at position i; control is
    {"id", "name", "type": "switch"|"selector", "default", "display"?}. Each source's variants
    keep their own inputs and conditioning and gain `when: {control id: i}`. Controls are the
    union in first-seen order (a control shared by several sources, e.g. a common Treble, must
    have the same definition apart from `display`), with the merge control first. Top-level
    weights come from the source at the control's default position. All sources must share one
    A2 config. The result's format_version is the highest of the sources'.
    """
    if len(docs) < 2:
        raise ValueError("merge needs at least two captures")
    ctype = control.get("type", "switch" if len(docs) == 2 else "selector")
    if ctype not in ("switch", "selector"):
        raise ValueError(f"merge control must be a switch or selector, not {ctype!r}")
    if ctype == "switch" and len(docs) != 2:
        raise ValueError("a switch merges exactly two captures")
    default_pos = int(control.get("default", 0))
    if not 0 <= default_pos < len(docs):
        raise ValueError(f"default position {default_pos} is not one of the {len(docs)} captures")
    config = docs[0]["config"]
    for d in docs[1:]:
        if d["config"] != config:
            raise ValueError("captures have different network configurations")
    cid = control["id"]
    merged_controls = [{**{k: v for k, v in control.items() if k != "positions"}, "type": ctype,
                        "default": default_pos, **({"positions": len(docs)} if ctype == "selector" else {})}]
    by_id = {cid: merged_controls[0]}
    variants = []
    for pos, d in enumerate(docs):
        controls, vs = validate(d)
        for c in controls:
            if c["id"] == cid:
                raise ValueError(f"capture {pos} already has a control named {cid!r}")
            if c["id"] in by_id:
                a = {k: v for k, v in by_id[c["id"]].items() if k != "display"}
                b = {k: v for k, v in c.items() if k != "display"}
                if a != b:
                    raise ValueError(f"control {c['id']!r} differs between captures: {a} vs {b}")
            else:
                by_id[c["id"]] = c
                merged_controls.append(c)
        for v in vs:
            if cid in v.get("when", {}):
                raise ValueError(f"capture {pos} already varies {cid!r}")
            variants.append({**v, "when": {cid: pos, **v.get("when", {})}})
    out = copy.deepcopy(docs[default_pos])
    par = out["metadata"]["parametric"]
    versions = [str(d["metadata"]["parametric"]["format_version"]) for d in docs]
    par["format_version"] = max(versions, key=parse_version)
    par["controls"] = merged_controls
    par["variants"] = variants
    caps = [d["metadata"]["parametric"].get("capture") for d in docs]
    if any(caps):
        par["capture"] = {"merged_by": cid, "sources": caps}
    else:
        par.pop("capture", None)
    validate(out)
    return out


def describe(doc: Doc) -> str:
    """A short human-readable summary: version, size, controls and variants."""
    controls, variants = validate(doc)
    par = doc["metadata"]["parametric"]
    lines = [f".namp {par['format_version']}, A2 {doc['config']['layers'][0]['channels']} channels, "
             f"{len(doc['weights'])} weights, {len(variants)} variant(s)"]
    for c in controls:
        labels = (c.get("display") or {}).get("labels")
        extra = " / ".join(map(str, labels)) if labels else ""
        lines.append(f"  {c['id']:<16} {c['type']:<8} default {c['default']}  {extra}".rstrip())
    for v in variants:
        mix = v["conditioning"].get("mix")
        lines.append(f"  variant when {v.get('when', {})} inputs {v['inputs']}"
                     + (f" mix {len(mix['deltas'])}" if mix else ""))
    return "\n".join(lines)

"""Write `.namp` files from trained models (needs the `train` extra: torch and NAM).

    export_v1(controls, variants, out)   .namp 1.x from trained namp.knobnet.KnobA2 models
    level_metadata(nam_doc)              NAM's loudness/gain metadata, measured for a plain .nam
"""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from nam.models import init_from_nam
from nam.models.wavenet import WaveNet as WaveNetWrapper

from .format import FORMAT_VERSION_1_0, FORMAT_VERSION_1_1, SAMPLE_RATE, Doc, select_variant, validate

# NAM's own user-metadata fields (nam.models.metadata.UserMetadata); kept at metadata top level
NAM_USER_FIELDS = ("name", "modeled_by", "gear_type", "gear_make", "gear_model", "tone_type",
                   "input_level_dbu", "output_level_dbu")


def _nam_export(module) -> Doc:
    """NAM's own export of a NAM model (adds loudness, gain and the other standard metadata)."""
    with tempfile.TemporaryDirectory() as d:
        module.export(Path(d), basename="m")
        return json.loads((Path(d) / "m.nam").read_text())


def level_metadata(nam_doc: Doc) -> dict:
    """{"loudness", "gain"} as NAM's exporter computes them, for the weights of a plain .nam document."""
    model = init_from_nam(copy.deepcopy(nam_doc)).eval()
    meta = _nam_export(model)["metadata"]
    return {k: meta[k] for k in ("loudness", "gain") if k in meta}


def _linears_json(seq) -> list[dict]:
    """A torch MLP (Linear/GELU Sequential) as `.namp` MLP layers."""
    linears = [m for m in seq if isinstance(m, torch.nn.Linear)]
    return [{"in": lin.in_features, "out": lin.out_features,
             "activation": "gelu" if i < len(linears) - 1 else None,
             "weight": lin.weight.detach().double().flatten().tolist(),
             "bias": lin.bias.detach().double().tolist()} for i, lin in enumerate(linears)]


def _flat(module) -> np.ndarray:
    return np.asarray(WaveNetWrapper(module, sample_rate=SAMPLE_RATE)._export_weights(), dtype=np.float64)


def _outputs_note(net) -> str:
    return "s1_delta, t1, t2; each [layers][channels]" + ("; gain_log, gain_scale" if net.out_gain else "")


def _mix_json(net) -> dict:
    """KnobA2 weight mixing as flat weight-stream deltas: deltas[m] = stream(base + D_m) - stream(base)."""
    base = copy.deepcopy(net.base).double()
    w0 = _flat(base)
    deltas = []
    with torch.no_grad():
        for m in range(net.mix):
            tmp = copy.deepcopy(base)
            tl = tmp._layer_arrays[0]
            for j, layer in enumerate(tl._layers):
                layer.conv.weight.add_(net.d_conv[j][m].double())
                layer._layer1x1.weight.add_(net.d_1x1[j][m].double())
            tl._head_rechannel.weight.add_(net.d_head[m].double())
            deltas.append([float(x) for x in (_flat(tmp) - w0).astype(np.float32)])
    return {"mlp": _linears_json(net.mix_mlp), "deltas": deltas}


def _conditioning(net, base_module) -> dict:
    cond = {
        "type": "a2_film_mlp",
        "outputs": _outputs_note(net),
        "base_weights": [float(x) for x in _flat(base_module)],
        "mlp": _linears_json(net.mlp),
    }
    if getattr(net, "mix", 0):
        cond["mix"] = _mix_json(net)
    return cond


def _check_net_inputs(v: dict) -> None:
    net = v["net"]
    mlps = [("mlp", net.mlp)] + ([("mix mlp", net.mix_mlp)] if getattr(net, "mix", 0) else [])
    for name, seq in mlps:
        n_in = next(m for m in seq if isinstance(m, torch.nn.Linear)).in_features
        if n_in != len(v["inputs"]):
            raise ValueError(f"variant {v['when']}: {name} takes {n_in} inputs but `inputs` lists {len(v['inputs'])}")


def _bake_with_base(net, base_module, knobs: list[float]):
    """KnobA2.bake() using a given base (for switch-base variants)."""
    saved = net.base
    try:
        net.base = base_module
        sw, net.switch_idx = net.switch_idx, []
        return net.bake(knobs)
    finally:
        net.base = saved
        net.switch_idx = sw


def export_v1(controls: list[dict], variants: list[dict], out: Path, user_metadata: dict | None = None,
              capture: dict | None = None) -> Doc:
    """Write a .namp 1.x file and return its document.

    controls: [{"id", "name", "type": "knob"|"switch"|"selector", "default", "positions"?, "display"?}]
    variants: [{"when": {switch/selector id: position}, "inputs": [knob and switch ids fed to the MLP],
                "net": trained KnobA2}]. A KnobA2 trained with switch_bases expands into one
                variant per base (inputs then include the switches, as in training).
    user_metadata: NAM metadata fields (NAM_USER_FIELDS) for the top level. capture: the optional
    `capture` block (FORMAT.md section 6). The format version is 1.1.0 when any model uses weight
    mixing, else 1.0.0. The written document is checked with `namp.validate`, so anything a
    reader would refuse raises ValueError here.
    """
    expanded = []
    for v in variants:
        net = v["net"].cpu().eval()
        when = dict(v.get("when", {}))
        if getattr(net, "switch_idx", None):
            for cid in range(2 ** len(net.switch_idx)):
                w = dict(when)
                for bit, i in enumerate(net.switch_idx):
                    w[v["inputs"][i]] = (cid >> bit) & 1
                expanded.append({"when": w, "inputs": v["inputs"], "net": net, "base": net.base_for(cid)})
        else:
            expanded.append({"when": when, "inputs": v["inputs"], "net": net, "base": net.base})
    if not expanded:
        raise ValueError("a .namp needs at least one variant")
    for v in expanded:
        _check_net_inputs(v)
    defaults = {c.get("id"): c.get("default") for c in controls}
    default_variant = select_variant(expanded, defaults)
    if default_variant is None:
        raise ValueError(f"no variant covers the default positions {defaults}")
    by_id = {c["id"]: c for c in controls}
    knob_defaults = [float(by_id[i]["default"]) for i in default_variant["inputs"] if i in by_id]
    if len(knob_defaults) != len(default_variant["inputs"]):
        raise ValueError(f"variant inputs {default_variant['inputs']} name controls this file doesn't have")
    baked = _bake_with_base(default_variant["net"], default_variant["base"], knob_defaults)
    doc = _nam_export(WaveNetWrapper(baked, sample_rate=SAMPLE_RATE))
    for k in NAM_USER_FIELDS:
        if user_metadata and user_metadata.get(k) is not None:
            doc["metadata"][k] = user_metadata[k]
    uses_mix = any(getattr(v["net"], "mix", 0) for v in expanded)
    doc["metadata"]["parametric"] = {
        "format_version": FORMAT_VERSION_1_1 if uses_mix else FORMAT_VERSION_1_0,
        "controls": controls,
        "variants": [{"when": v["when"], "inputs": v["inputs"], "conditioning": _conditioning(v["net"], v["base"])}
                     for v in expanded],
        **({"capture": capture} if capture else {}),
    }
    validate(doc)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc))
    return doc

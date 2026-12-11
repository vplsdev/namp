# `.namp`: parametric capture format, version 1.1

Status: **proposal**, open for discussion. It is not part of Neural Amp Modeler and is not
endorsed by its authors. The key words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

Reference implementation: `namp/format.py` (Python, numpy only); conformance vectors:
`tests/vectors/` (section 6).

## 1. Goals

1. **One file per piece of gear**: all its knobs and switches.
2. **Runs wherever NAM A2 runs**, at the per-sample cost of a plain A2 model. Control changes
   recompute ("bake") the A2 weights; audio only ever runs through a stock A2 network.
3. **Graceful fallback**: the file is a valid A2 `.nam`; a player without `.namp` support plays
   the default setting.
4. **Open and simple**: JSON, no binary blobs, a reference implementation, conformance vectors.

## 2. File layout

A `.namp` file is a NAM model JSON document (`version`, `architecture`, `config`, `weights`,
`sample_rate`, `metadata`) where:

- `architecture` is `"WaveNet"` and `config` is an A2 Lite or A2 Full configuration (2.4);
- `weights` is the model **baked at the default control positions** (2.3), so that plain players
  play the default setting;
- `metadata.parametric` describes the controls and how to bake any setting.

The `.namp` extension keeps parametric files apart from snapshots in file browsers; the content
is a valid `.nam`.

```json
"parametric": {
  "format_version": "1.0.0",
  "controls": [
    {"id": "gain",   "name": "Gain",   "type": "knob",   "default": 0.5,
     "display": {"min": 0, "max": 10}},
    {"id": "master", "name": "Master", "type": "knob",   "default": 0.4},
    {"id": "pull",   "name": "Pull",   "type": "switch", "default": 0,
     "display": {"labels": ["Off", "On"]}},
    {"id": "voice",  "name": "Voice",  "type": "selector", "positions": 3, "default": 0,
     "display": {"labels": ["Clean", "Crunch", "Lead"]}}
  ],
  "variants": [
    {"when": {"voice": 0}, "inputs": ["gain", "master", "pull"], "conditioning": { ... }},
    {"when": {"voice": 1}, "inputs": ["gain", "master", "pull"], "conditioning": { ... }},
    {"when": {"voice": 2}, "inputs": ["gain", "master", "pull"], "conditioning": { ... }}
  ],
  "capture": { ... }          // section 7, optional
}
```

### 2.1 Controls

`controls` is a list. Each control is an object:

| field | meaning |
|---|---|
| `id` | REQUIRED. Matches `[a-z0-9_]+`; unique within the file |
| `name` | REQUIRED. String to show |
| `type` | REQUIRED. `knob` (continuous, normalized 0..1 = minimum..maximum rotation), `switch` (position 0 or 1) or `selector` (position `0..positions-1`) |
| `positions` | selectors only, REQUIRED: integer >= 2 |
| `default` | REQUIRED. Knobs: a number in 0..1. Switches and selectors: an integer position |
| `display` | optional object: `min`/`max`/`unit` for a knob's dial scale; `labels` for a switch or selector, a list of strings with exactly one entry per position. Display only: models always see normalized values |

The order of `controls` is the order a player SHOULD show them in (e.g. the faceplate's).

Knob values are the physical rotation, normalized, **not** dB or percent: a capture records
where the knob was, and the model learns the taper.

### 2.2 Variants

`variants` is a non-empty list. A **variant** is one bakeable model (2.3):

| field | meaning |
|---|---|
| `when` | REQUIRED object `{control id: position}`. Every key MUST be the id of a switch or selector of the file, and every value an integer position of that control. `{}` applies everywhere |
| `inputs` | REQUIRED, non-empty list of distinct ids of knobs and switches of the file, fed to the MLP in this order. Selectors MUST NOT appear: a selector is never an MLP input; its positions select variants through `when` |
| `conditioning` | REQUIRED, how to bake (2.3) |

**Selection.** For the current control values, the active variant is the **first variant in file
order** whose `when` entries all equal the current positions. Controls not named in `when` do not
constrain it. A file MAY cover only some combinations of positions; a player disables positions
that select no variant. The default positions MUST select a variant.

**Inputs.** The MLP input vector holds the current value of each control in `inputs`, in order:
a knob feeds its value clamped to 0..1; a switch feeds exactly 0.0 or 1.0, never a value in
between (players MUST NOT smooth or interpolate switch inputs). There is no encoding for
selectors: a file that has a selector gives each of its positions its own variant(s).

**Recommended layout: one variant whose `inputs` include the switches.** The file then holds one
MLP for every switch position. Per-combination variants stay available, e.g. for switches that
change the circuit completely, or for files merged from per-channel captures.

### 2.3 Conditioning `a2_film_mlp`

```json
"conditioning": {
  "type": "a2_film_mlp",
  "base_weights": [...],   // A2 weight stream (2.4) before folding
  "mlp": [                 // `inputs` values -> outputs
    {"in": 3,  "out": 64, "activation": "gelu", "weight": [... out x in, row-major ...], "bias": [...]},
    {"in": 64, "out": 64, "activation": "gelu", ...},
    {"in": 64, "out": 554, "activation": null, ...}   // A2 Full: 3 x 23 layers x 8 channels + 2
  ],
  "outputs": "s1_delta, t1, t2; each [layers][channels]; gain_log, gain_scale"
}
```

- `type`: REQUIRED, `"a2_film_mlp"`.
- `base_weights`: REQUIRED, an A2 weight stream (2.4) of the file's config.
- `mlp`: REQUIRED, a non-empty list of dense layers applied in order, `h = activation(W h + b)`.
  Each layer has integer `in` and `out` (> 0), `weight` (`out x in` values, row-major), `bias`
  (`out` values) and `activation`, which is REQUIRED and is `"gelu"` or `null` (identity). The
  first layer's `in` equals `len(inputs)`; every other layer's `in` equals the previous layer's
  `out`. GELU is exact: `0.5 x (1 + erf(x / sqrt 2))`.
- `outputs`: optional, informational only.

**MLP output layout.** With `L` layers and `C` channels, the last layer has `3·L·C` or
`3·L·C + 2` outputs `o`:
`s1_delta[j][i] = o[j·C + i]`, `t1[j][i] = o[L·C + j·C + i]`, `t2[j][i] = o[2·L·C + j·C + i]`,
and, when present, `gain_log = o[3·L·C]`, `gain_scale = o[3·L·C + 1]`. Without them the gain
is 1.

**Baking.** Start from `w` = `base_weights` (after mixing, below). With `s1 = 1 + s1_delta`
and `g = exp(gain_log) · gain_scale`, for every layer `j` and channel `i`:
1. conv weights of output channel `i` (all input channels and taps) `*= s1[j][i]`;
   conv bias `b[i] = s1[j][i] · b[i] + t1[j][i]`; input-mixer weight `i *= s1[j][i]`;
2. 1x1 bias `b1x1[i] += Σ_n W1x1[i][n] · t2[j][n]` (`W1x1` as in `w`, i.e. not scaled);
3. head bias `+= Σ_m Σ_k Whead[m][k] · Σ_j t2[j][m]` (`Whead[m][k]`: input channel `m`, tap `k`);
4. finally head weights and head bias `*= g`.

All other weights (rechannel, head scale) are copied unchanged. The reference computes in
float64 and stores float32. The output gain carries level (output knobs can span 60 dB or more)
and polarity (some switches add an inverting stage). Reference: `namp/format.py::bake_flat`.

**Weight mixing** (optional `mix`, format 1.1). The inputs can also move the weights themselves:

```json
"mix": {
  "mlp": [ ... same layout as "mlp", `inputs` values -> M outputs c[0..M-1] ... ],
  "deltas": [[... full A2 weight stream ...], ...]   // M arrays
}
```

`mix.mlp` follows the `mlp` rules and takes the same inputs; its last layer has `M` outputs, one
per entry of `deltas`. Each delta is an A2 weight stream of the file's config (zero where a
weight does not mix). Before the folding above, the base becomes
`w = base_weights + Σ_m c[m] · deltas[m]`; every folding step then reads `w` instead of
`base_weights`. A file that uses `mix` MUST declare `format_version` 1.1.0 or later.

### 2.4 The A2 configuration and weight stream

All variants share the top-level `config`: `weights`, every `base_weights` and every `mix` delta
are weight streams of that one config and have its length.

`config` MUST be an **A2 Lite or A2 Full** configuration, exactly as NeuralAmpModelerCore's A2
detector (`nam::wavenet::a2_fast::is_a2_shape`) accepts it:

- `layers` has exactly one entry; `head` is absent or null; `condition_dsp` is absent or null;
  `head_scale` is a number; `in_channels` is absent or 1;
- in the layer array: `input_size` = `condition_size` = 1; `channels` = `bottleneck` = C, with
  C = 3 (Lite) or 8 (Full);
  `kernel_sizes` = `[6]×14 + [15, 15] + [6]×7` (23 layers);
  `dilations` = `[1, 3, 7, 17, 41, 101, 239]×2 + [1, 13] + [1, 3, 7, 17, 41, 101, 239]`;
  `activation` = 23 × `{"type": "LeakyReLU", "negative_slope": 0.01}`;
  `gating_mode` absent, null or 23 × `"none"`; `gated` not true; `secondary_activation` absent,
  null or 23 × null;
  `head1x1` absent or not active; `layer1x1` active with `groups` 1;
  `head` = `{"out_channels": 1, "kernel_size": 16, "bias": true}` (`head_dilation` absent or 1);
  no `*_film` entry active (`conv_pre_film`, `conv_post_film`, `input_mixin_pre_film`,
  `input_mixin_post_film`, `activation_pre_film`, `activation_post_film`, `layer1x1_post_film`,
  `head1x1_post_film`); `groups_input` and `groups_input_mixin` absent or 1; `slimmable` absent
  or null.

The weight stream is NAM's flat WaveNet weight order:

| part | values |
|---|---|
| rechannel (1 -> C, no bias) | C |
| then for each layer j = 0..22 (kernel size K_j = `kernel_sizes[j]`): | |
| &nbsp;&nbsp;conv weight `[out C][in C][K_j]` | C·C·K_j |
| &nbsp;&nbsp;conv bias | C |
| &nbsp;&nbsp;input mixer weight (1 -> C, no bias) | C |
| &nbsp;&nbsp;1x1 weight `[out C][in C]` | C·C |
| &nbsp;&nbsp;1x1 bias | C |
| head rechannel weight `[in C][taps 16]` | C·16 |
| head bias | 1 |
| head scale | 1 |

Arrays are row-major: `[out C][in C][K]` means index `(out · C + in) · K + k`. The stream has
1,871 values for A2 Lite and 12,146 for A2 Full.

## 3. Reader requirements

A reader MUST refuse a file (and not play it) when:

1. `format_version` is not `MAJOR.MINOR.PATCH`, or is newer than the reader implements (section 5);
2. `config` is not A2 Lite or A2 Full (2.4), or any weight stream has the wrong length;
3. a control breaks 2.1: an `id` that doesn't match `[a-z0-9_]+` or repeats, a missing `name`,
   an unknown `type`, a selector without integer `positions` >= 2, a `default` out of range, or
   `display.labels` whose length differs from the number of positions;
4. a variant breaks 2.2: a `when` key that isn't a switch or selector of the file, a `when` value
   that isn't one of its positions, or `inputs` that are empty, repeat an id, or name a selector
   or an id that is not a control of the file;
5. the default positions select no variant;
6. a `conditioning.type` other than `a2_film_mlp`, an MLP layer that breaks 2.3 (missing or
   unknown `activation`, shapes that don't chain, wrong `weight`/`bias` lengths), a last MLP
   layer with other than `3·L·C` or `3·L·C + 2` outputs, or a `mix` whose `deltas` don't match
   its MLP's outputs.

A reader MAY ignore fields this document doesn't define.

## 4. Player requirements

1. **Knobs**: bake when a knob moves. Players MAY smooth knob values (e.g. one-pole, 20-50 ms),
   bake on a control-rate grid, interpolate between consecutive baked weight sets, or bake only
   when a knob stops (with a short crossfade): playing slightly stale or interpolated weights
   while a knob moves is valid. Swap weights **without resetting the network state**.
2. **Switches and selectors**: the MLP sees each switch as exactly 0 or 1 (2.2). To avoid a
   click, a player SHOULD crossfade (about 10-20 ms) from the network at the old position to a
   network baked at the new position and run on the same recent input, rather than swapping
   weights abruptly.
3. Clamp knob values to 0..1.
4. Prewarm the network with the current controls on load.
5. When a user loads a file, a player SHOULD set every control to its `default`; a restored
   session keeps its saved values.

## 5. Versioning and compatibility

- `format_version` is `MAJOR.MINOR.PATCH`. A minor version MAY add features that change how a
  file sounds (1.1 added `mix`), so a reader MUST refuse a file whose major version differs from
  its own or whose minor version is newer than the newest it implements. Patch versions never
  change the format.
- A writer MUST write the lowest version whose features the file uses: `1.1.0` if any variant
  has `conditioning.mix`, else `1.0.0`. Files that don't use newer features thus stay readable
  by older readers.
- Renaming `.namp` to `.nam` plays the default setting in any A2 player (by design).
- The top-level `metadata.loudness` and `metadata.gain` (written by NAM's exporter) describe the
  default setting only. A plain `.nam` baked from a `.namp` at another setting SHOULD measure
  them again or leave them out (`namp.to_nam` does this).

## 6. Conformance

A conforming implementation reproduces the vectors in `tests/vectors/`, listed in
`expected.json`. Missing controls take their defaults; knob values outside 0..1 are clamped.

- **Bake cases** (`cases`): for each file and setting, the baked A2 weight stream. Baked weights
  MUST match within an absolute difference of 1e-6 per weight.
- **Audio cases** (`audio`): `audio/input.f32` (0.25 s at 48 kHz, raw little-endian float32)
  processed, from zero history, by an A2 network with the weights baked at the case's setting.
  The expected output `y` is NAM's reference PyTorch engine (`neural-amp-modeler`). An
  implementation's output `z` MUST satisfy `max|z - y| <= 1e-4 · max|y|` and
  `Σ(z - y)² / Σy² <= 1e-8` (the values are also in `expected.json`).

The vectors cover format 1.0 (knobs and a switch selecting between two variants) and 1.1
(`mix`), A2 Lite. Regenerate them with `uv run python tools/make_test_vectors.py`.

## 7. Capture metadata (optional)

`metadata.parametric.capture` is an optional object describing how the file was made. It is
informational: players MUST NOT change the sound based on it, and its content is free-form.
Suggested keys:

```json
"capture": {
  "gear": "Example Amp 50", "creator": "...", "date": "2026-11-20",
  "signal": {"id": "nam_v3", "seconds_per_setting": 43},
  "settings": 480,
  "interface": {"input_dbu_at_0dbfs": 9.0, "output_dbu_at_0dbfs": 9.0, "latency_samples": 7},
  "quality": {"metric": "spec_db", "median": 2.7, "p90": 3.6, "heldout_settings": 96}
}
```

`settings`: number of control settings recorded. `interface`: recording levels, so players can
match the gear's real input sensitivity. `quality`: accuracy on settings held out of training
(`spec_db`: mean absolute log-magnitude STFT difference in dB, as computed by
`namp.model.spec_db`).

## 8. Open items

- Knob taper metadata for display; per-variant loudness metadata.
- A JSON Schema; vectors with selectors, merged files and A2 Full.
- Smaller storage (e.g. int8 or low-rank output layers).

## Appendix A. Bake cost (informative)

A bake runs the variant's MLP(s) and the folding. Counted in multiply-adds (MAC), with `N` the
weight-stream length (1,871 or 12,146) and `P = 3·23·C (+2)` the FiLM outputs (207/209 for
Lite, 552/554 for Full):

- MLP: `Σ in·out` over its layers. With `K` inputs and two hidden layers of width `H`:
  `K·H + H·H + H·P`. For A2 Full, `K = 7`, `H = 64`: about 40 k MAC, 89% of it in the output layer.
- Folding: about `N` MAC (each weight is scaled or copied once).
- `mix`: `M·N` MAC for `M` deltas, plus its MLP. With `M = 32` on A2 Full that is about 389 k
  MAC, which dominates the bake; the file also stores `M·N` extra values per variant.

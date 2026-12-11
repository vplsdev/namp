# namp

Reference implementation of **`.namp`**, a proposed open file format for parametric
[Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler) captures: one file that
covers every knob and switch setting of an amp or pedal, instead of one snapshot per setting.
It is a proposal for discussion, not part of or endorsed by the NAM project.

- Audio runs through a stock A2 WaveNet. Moving a knob recomputes ("bakes") plain A2 weights from
  a small MLP; playback costs the same per sample as an A2 snapshot.
- A `.namp` is a valid `.nam` whose weights are the default setting, so any NAM player can load it.
- The format is JSON with a short spec ([FORMAT.md](FORMAT.md)), this Python reference, and
  conformance vectors (baked weights and audio). A header-only C++ reader (`namp.h`) and a player
  plugin live in [vplsdev/namp-player](https://github.com/vplsdev/namp-player).

Reading, validating and baking need only numpy. Writing `.namp` files from trained models and the
training code need the `train` extra (PyTorch, neural-amp-modeler, pedalboard, auraloss).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```sh
git clone https://github.com/vplsdev/namp && cd namp
uv sync                      # creates .venv with the train extra and dev tools
uv run pytest                # about 20 s on a laptop
```

Inspect, bake and play a `.namp` (the test vectors are small real files):

```sh
uv run namp info tests/vectors/v1_lite_switch.namp
uv run namp bake tests/vectors/v1_lite_switch.namp bright.nam gain=0.8 bright=1   # plain .nam, any player
uv run namp render tests/vectors/v1_lite_switch.namp di.wav out.wav gain=0.8      # di.wav: any 48 kHz mono DI
```

The same from Python:

```python
import namp

doc = namp.read("tests/vectors/v1_lite_switch.namp")       # load + validate
weights = namp.bake_doc(doc, {"gain": 0.8, "bright": 1})   # flat A2 weight stream (numpy float32)
plain = namp.to_nam(doc, {"gain": 0.8})                    # a .nam document at that setting
```

Only the format, with numpy alone: `pip install namp` (once published) or
`pip install git+https://github.com/vplsdev/namp`.

Train a tiny model of a synthetic pedal and export it as a `.namp`
([examples/quickstart.py](examples/quickstart.py), a few minutes on a CPU):

```sh
uv run python examples/quickstart.py
uv run namp info out/quickstart.namp
```

## Library

| module | needs | what it is for |
|---|---|---|
| `namp` (`namp.format`) | numpy | the format: `read`, `validate`, `bake_doc`, `to_nam`, `merge_by_switch`, `describe` |
| `namp.cli` | numpy | the `namp` command (`render` needs the train extra) |
| `namp.export` | train | `export_v1`: write a `.namp` from trained `KnobA2` models |
| `namp.api` | train | train and evaluate from in-memory takes: `train_model`, `evaluate`, frozen `PRESETS` |
| `namp.knobnet` | train | `KnobA2`, the knob-conditioned A2 whose knob effects fold into plain A2 weights |
| `namp.model` | train | A2 configs, checkpoints (`load`, `save`), `predict`, metrics (`esr`, `spec_db`) |
| `namp.render` | train | render a plugin at many settings (pedalboard); `random_points` (Latin hypercube) |

A take is the gear's output recorded while playing the NAM v3 capture signal at one setting.
`namp.api.train_model(takes, x, out, preset="capture-software-v2")` trains with a frozen recipe
(presets never change in place, so a model's recorded preset always means the same recipe).
That preset uses a 256-wide MLP and weight mixing with 32 deltas (format 1.1), so its files and
bakes are much larger than those of a plain FiLM model; FORMAT.md appendix A gives the formulas.

## Training from a plugin

Plugins give reproducible data at any setting. To train from renders of a VST3 plugin:

```sh
# data/ holds renders (~27 MB per setting) and models; not in git
mkdir -p data/signals && cp /path/to/nam/v3_0_0.wav data/signals/nam_v3_input.wav

uv run python -m namp.render targets/dm_rat.json --random 120 --seed 0 --out data/renders/dm_rat/train120
uv run python -m namp.render targets/dm_rat.json --random 96 --seed 100 --out data/renders/dm_rat/test96
uv run python -m namp.train data/renders/dm_rat/train120 --arch knob --out-gain --loss esr --out data/models/rat.pt
uv run python -m namp.eval data/renders/dm_rat/test96 data/models/rat.pt --out data/results/rat.json
```

A target JSON (`targets/dm_rat.json`, for the open-source
[dm-Rat](https://github.com/davemollen/dm-Rat)) names a plugin, the parameters held fixed and
the knobs to model; set `plugin` to where the plugin is installed.

## Development

```sh
uv run pytest                              # all tests
uv run ruff check .                        # lint
uv run python tools/make_test_vectors.py   # regenerate tests/vectors (deterministic)
```

## License

MIT, see [LICENSE](LICENSE).

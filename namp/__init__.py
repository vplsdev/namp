"""namp: reference implementation of the `.namp` parametric NAM format (FORMAT.md).

The format API below needs numpy only:

    import namp
    doc = namp.read("amp.namp")                       # load + validate
    weights = namp.bake_doc(doc, {"gain": 0.7})       # flat A2 weight stream at one setting
    plain = namp.to_nam(doc, {"gain": 0.7})           # a plain .nam document at that setting

Writing and training need the `train` extra (torch, NAM, pedalboard, auraloss):
    namp.export     export_v1: write a .namp from trained KnobA2 models
    namp.api        train and evaluate a parametric model from in-memory takes
    namp.knobnet    KnobA2, the knob-conditioned A2 network whose knobs fold into plain A2 weights
    namp.model      A2 configs, checkpoints (load/save), inference (predict) and metrics
    namp.render     render a plugin at many settings; random_points (Latin hypercube sampling)

Command line: `namp info|bake|render` (namp.cli); `python -m namp.<train|eval|render> --help`.
"""

from .format import (
    FORMAT_VERSION_1_0,
    FORMAT_VERSION_1_1,
    READER_VERSION,
    a2_layout,
    bake_doc,
    bake_flat,
    check_a2_config,
    describe,
    load,
    merge_by_switch,
    mlp_forward,
    parse_version,
    read,
    read_variants,
    resolve_settings,
    select_variant,
    to_nam,
    validate,
)

__all__ = [
    "FORMAT_VERSION_1_0", "FORMAT_VERSION_1_1", "READER_VERSION", "a2_layout", "bake_doc", "bake_flat",
    "check_a2_config", "describe", "load", "merge_by_switch", "mlp_forward", "parse_version", "read",
    "read_variants", "resolve_settings", "select_variant", "to_nam", "validate",
]

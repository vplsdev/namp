import copy
import json
from pathlib import Path

import numpy as np
import pytest

import namp

VEC = Path(__file__).parent / "vectors"


def _doc():
    return json.loads((VEC / "v1_lite_switch.namp").read_text())


def _shifted(doc, k):
    """A distinguishable second capture: same layout, different weights."""
    d = copy.deepcopy(doc)
    for v in d["metadata"]["parametric"]["variants"]:
        v["conditioning"]["base_weights"] = [w * k for w in v["conditioning"]["base_weights"]]
    return d


def test_merge_bakes_each_source_at_its_position():
    a, b = _doc(), _shifted(_doc(), 0.5)
    m = namp.merge_by_switch([a, b], {"id": "channel", "name": "Channel", "default": 1,
                                       "display": {"labels": ["Rhythm", "Lead"]}})
    ids = [c["id"] for c in m["metadata"]["parametric"]["controls"]]
    assert ids[0] == "channel" and len(ids) == len(set(ids))
    s = {"gain": 0.3, "tone": 0.8, "bright": 1}
    assert np.allclose(namp.bake_doc(m, {**s, "channel": 0}), namp.bake_doc(a, s))
    assert np.allclose(namp.bake_doc(m, {**s, "channel": 1}), namp.bake_doc(b, s))
    assert m["weights"] == b["weights"]  # top level from the default position


def test_merge_rejects_conflicting_controls():
    a, b = _doc(), _doc()
    b["metadata"]["parametric"]["controls"][0]["default"] = 0.123
    with pytest.raises(ValueError, match="differs"):
        namp.merge_by_switch([a, b], {"id": "channel", "name": "Channel"})

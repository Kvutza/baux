from __future__ import annotations

import pytest
from baux._fixtures.replay import load_fixture

try:
    from baux._rust import BayesOptimizer  # noqa: F401

    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False

pytestmark = pytest.mark.skipif(not RUST_AVAILABLE, reason="Rust not available")


def test_001():
    data1 = load_fixture("tenzawrseed1")
    lengths1 = [float(step["tr_length"]) for step in data1["steps"]]
    assert lengths1 == [0.8, 0.8, 0.8, 0.4]

    data = load_fixture("tenzawrseed2")
    lengths = [float(step["tr_length"]) for step in data["steps"]]
    assert lengths == [0.8, 0.8, 0.4, 0.4]
    batch_mins = [min(v[0] for v in step["tell_y"]) for step in data["steps"]]
    assert len(set(batch_mins)) > 1

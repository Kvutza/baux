from __future__ import annotations

import pytest
from baux._fixtures.catalog import EXPECTED_OPTIMIZER_FIXTURE_NAMES
from baux._fixtures.replay import _config, load_fixture, replay_check

pytest.importorskip("baux._rust")


@pytest.mark.parametrize("name", EXPECTED_OPTIMIZER_FIXTURE_NAMES)
def test_001(name: str):
    data = load_fixture(name)
    config = _config(name)
    replay_check(data, config)

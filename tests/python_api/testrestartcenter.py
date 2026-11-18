from dataclasses import replace

import pytest
from baux.config import RegionalSearchPolicy, RestartCenterPolicy, turbo_zero
from baux.config.encode import encode


def testcenterdefault():
    policy = RegionalSearchPolicy()
    assert policy.restart_center == RestartCenterPolicy()
    encoded = encode(replace(turbo_zero(), trust_region=policy))
    assert encoded is not None
    assert encoded["region_restart_candidates"] == 1
    assert encoded["region_restart_center_selection"] == "first"


def testcenternondefault():
    policy = RegionalSearchPolicy(
        restart_center=RestartCenterPolicy(candidates=32, selection="maximin")
    )
    encoded = encode(replace(turbo_zero(), trust_region=policy))
    assert encoded is not None
    assert encoded["region_restart_candidates"] == 32
    assert encoded["region_restart_center_selection"] == "maximin"


@pytest.mark.parametrize("candidates", [0, -1])
def testcenterpositive(candidates):
    with pytest.raises(ValueError, match="candidates must be positive"):
        RestartCenterPolicy(candidates=candidates)


@pytest.mark.parametrize("candidates", [True, 1.5])
def testcenterinteger(candidates):
    with pytest.raises(TypeError, match="candidates must be an integer"):
        RestartCenterPolicy(candidates=candidates)


def testcenterselection():
    with pytest.raises(ValueError, match="selection"):
        RestartCenterPolicy(selection="unknown")  # ty: ignore[invalid-argument-type]


def testregioncenterrequired():
    with pytest.raises(TypeError, match="RestartCenterPolicy"):
        RegionalSearchPolicy(restart_center=None)  # ty: ignore[invalid-argument-type]

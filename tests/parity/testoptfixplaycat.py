from __future__ import annotations

from pathlib import Path

import pytest
from baux._fixtures.capture import output_path
from baux._fixtures.catalog import (
    EXPECTED_OPTIMIZER_FIXTURE_NAMES,
    FIXTURE_GENERATOR_ENTRIES,
    PREFIX_CONFIG,
    catalog_names,
    entry_name,
    name_prefix,
    subdir_entry,
)
from baux._fixtures.replay import FIXTURES_ROOT, _config, load_fixture


def test_catalogfixturenames():
    assert catalog_names() == EXPECTED_OPTIMIZER_FIXTURE_NAMES
    assert len(EXPECTED_OPTIMIZER_FIXTURE_NAMES) == 21


def test_catalogfiles():
    actual = {
        path.stem
        for subdir in ("optimizer", "morbo")
        for path in (FIXTURES_ROOT / subdir).glob("*.toml")
    }
    assert set(catalog_names()) == actual


def test_001():
    root = Path(__file__).resolve().parents[2]
    for entry in FIXTURE_GENERATOR_ENTRIES:
        assert entry.config_key in PREFIX_CONFIG
        subdir = subdir_entry(entry)
        assert (subdir == "morbo") == entry.morbo
        for seed in (0, 1, 2):
            name = f"{entry.prefix}{seed}"
            assert entry_name(name) == entry
            assert name_prefix(name) == entry.prefix
            assert _config(name) is PREFIX_CONFIG[entry.config_key]
            gen_path = output_path(entry, seed, root)
            assert gen_path == root / "tests" / "fixtures" / subdir / f"{name}.toml"
            assert load_fixture(name) is not None


@pytest.mark.parametrize(
    "name", ["missing_seed0", "teucboneseed0.toml", "../teucboneseed0"]
)
def test_fixture(name):
    with pytest.raises(ValueError, match="unknown fixture name"):
        entry_name(name)

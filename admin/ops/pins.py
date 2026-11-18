"""Load declarative upstream revisions and checksums from admin/pins.json."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

PINS_PATH = Path(__file__).resolve().parents[1] / "pins.json"


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    return json.loads(PINS_PATH.read_text(encoding="utf-8"))


def pin(name: str) -> dict[str, Any]:
    return load()[name]

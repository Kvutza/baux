from __future__ import annotations

import baux
import baux.experimental
import baux.experimental.multi_region

assert baux.__file__
assert baux.experimental.__file__
assert baux.experimental.multi_region.__file__

try:
    import baux.bx
except ImportError:
    print("baux wheel consumer: skipped (bx unavailable)")
else:
    assert baux.bx.__file__
    print("baux wheel consumer: ok")

from typing import Dict, Optional

r: Optional[dict[str, int]] = None
r = {}
assert r is not None

s: Optional[Dict[str, int]] = {}
assert s is not None


def make() -> int:
    t: Optional[dict[str, int]] = None
    t = {"a": 1}
    assert t is not None
    return 0


make()

from typing import Optional

r: Optional[dict[str, int]] = {"a": 1}
r = {}
assert r is None

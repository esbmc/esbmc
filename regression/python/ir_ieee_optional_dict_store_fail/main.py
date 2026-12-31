from typing import Optional

inner: Optional[dict[str, str]] = None
d: dict[str, str] = {}
inner = d
assert inner is None

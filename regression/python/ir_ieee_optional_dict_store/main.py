# A dict stored into an Optional[dict] must be wrapped under --ir-ieee as in
# the default encoding; the unwrapped store was a Z3 sort error.
from typing import Optional

inner: Optional[dict[str, str]] = None
d: dict[str, str] = {}
inner = d
assert inner is not None

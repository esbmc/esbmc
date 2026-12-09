from typing import Optional
c: Optional[int] = 3.5
assert c is None or isinstance(c, int)

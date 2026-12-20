from typing import Optional, Tuple

# Issue #11273: subscripting a non-None Optional[Tuple] is fine.
value: Optional[Tuple[int, int]] = (1, 2)
assert value[0] == 1
assert value[1] == 2

from typing import Optional, Tuple

# Issue #11273: subscripting a None Optional[Tuple] must raise TypeError.
value: Optional[Tuple[int, int]] = None
assert value[0] == 0

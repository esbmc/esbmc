from typing import Any


def in_range(a: Any) -> bool:
    return 0 <= a <= 10


x: int = nondet_int()
assert in_range(x) == (x >= 0 and x <= 10)

from __future__ import annotations


# An int stored in a uint64 tuple member converts to the member's type.
def f(x: int) -> tuple[uint64, int]:
    return (x, 1)


r = f(5)
assert r[0] == 5
assert r[1] == 1

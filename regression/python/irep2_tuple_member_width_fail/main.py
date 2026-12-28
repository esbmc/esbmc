from __future__ import annotations


def f(x: int) -> tuple[uint64, int]:
    return (x, 1)


r = f(5)
assert r[0] == 6

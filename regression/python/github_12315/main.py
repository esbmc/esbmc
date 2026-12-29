from typing import Any


def f(v: Any):
    assert v in [1, 2]
    assert v not in [3, 4]


f(1)
f(2)

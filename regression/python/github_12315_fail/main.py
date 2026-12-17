from typing import Any


def f(v: Any):
    assert v not in [1, 2]


f(1)

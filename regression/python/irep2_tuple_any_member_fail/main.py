from typing import Any


def f(v: Any):
    assert v not in (True, 7)


f(True)

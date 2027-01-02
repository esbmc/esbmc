from typing import Any


def f(v: Any):
    assert v in (True, 7)
    assert v not in (False, 8)


f(True)

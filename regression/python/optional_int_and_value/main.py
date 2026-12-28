from typing import Optional


def f(a: Optional[int] = None):
    return a and 1


assert f() is None
assert f(2) == 1 and f(0) == 0

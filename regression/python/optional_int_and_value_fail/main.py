from typing import Optional


def f(a: Optional[int] = None):
    return a and 1


assert f() is None
assert f(5) is None

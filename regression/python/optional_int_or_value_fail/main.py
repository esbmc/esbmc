from typing import Optional


def f(a: Optional[int] = None):
    return a or 1


assert f() == 1
assert f(3) == 1

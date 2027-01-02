from typing import Optional


def f(a: Optional[int] = None):
    return a or 1


assert f() == 1 and f(0) == 1 and f(3) == 3

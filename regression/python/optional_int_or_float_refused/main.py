from typing import Optional


def f(width: Optional[int] = None) -> float:
    return width or 1.5


assert f() == 1.5

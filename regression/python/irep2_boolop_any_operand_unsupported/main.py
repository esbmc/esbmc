from typing import Any


def f(x: Any) -> int:
    y = x and "a"
    return 1


assert f(1) == 1

from typing import Any


def rebind(x: Any, c: bool) -> bool:
    if c:
        x = 1
    else:
        x = "ab"
    return x == 1


assert rebind(None, False)

from collections import deque


def f(c: bool) -> bool:
    d = [1]
    if c:
        d = deque([1])
    return hasattr(d, "sort")


assert f(False)

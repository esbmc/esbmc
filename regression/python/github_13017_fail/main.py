from typing import Callable


def add(a: int, c: int) -> int:
    return a + c


def get() -> Callable[[int, int], int]:
    return add


z = [get()(1, 2) for i in range(2)]
assert z[1] == 4

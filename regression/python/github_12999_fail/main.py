from typing import Callable


def add(a: int, b: int) -> int:
    return a + b


def get() -> Callable[[int, int], int]:
    return add


n = 0
q = add if n == 0 else get()
assert q(1, 2) == 4

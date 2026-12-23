from typing import Callable


def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


def get() -> Callable[[int, int], int]:
    return sub


n = 0
q = add if n == 0 else get()
assert q(1, 2) == 3
r = add if n == 1 else get()
assert r(5, 2) == 3
s = get() if n == 0 else add
assert s(5, 2) == 3


def pick(k: int) -> int:
    f = add if k > 0 else get()
    return f(4, 1)


assert pick(1) == 5
assert pick(0) == 3

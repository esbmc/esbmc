# The call that returns the callee runs before the arguments (#12773).
from typing import Callable

n = 0
d = {"k": 5}


def t() -> int:
    global n
    n += 1
    return n


def add(a: int, b: int) -> int:
    return a * 10 + b


def get() -> Callable[[int, int], int]:
    global n
    n += 1
    return add


assert get()(n, d["k"]) == 15
assert get()(n, d["k"] + t()) == 28
c = 0
while n < 9 and get()(n, d["k"]) < 50:
    c += 1
assert c == 1
assert n == 5

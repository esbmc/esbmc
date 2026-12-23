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


assert get()(n, d["k"]) == 5

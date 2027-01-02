# A call in an asserted `and` runs after the operands before it (#12773).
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


assert n == 0 and get()(n, d["k"]) == 15
assert n == 1 and add(t(), d["k"]) == 25
assert n == 7 or (n == 2 and get()(n, d["k"]) == 35)

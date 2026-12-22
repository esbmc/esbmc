# Each call goes through a function value (#12773).
from typing import Callable


class Holder:

    def __init__(self, op: Callable[[int, int], int]) -> None:
        self.op = op


n = 0
s = "ab"


def t() -> int:
    global n, s
    n += 1
    s = "yz"
    return n


def add(a: int, b: int) -> int:
    return a * 10 + b


def same(a: str, b: int) -> bool:
    return a == "ab"


def get() -> Callable[[int, int], int]:
    return add


def through(f: Callable[[int, int], int]) -> int:
    return f(n, t())


def through_str(f: Callable[[str, int], bool]) -> bool:
    return f(s, t())


by_name = {"add": add}
h = Holder(add)

r1 = by_name["add"](n, t() + 0)
r2 = get()(n, t())
r3 = (lambda a, b: a * 10 + b)(n, t())
r4 = through(add)
r5 = h.op(n, t() + 0)
s = "ab"
r6 = through_str(same)
assert r1 == 11 or r2 == 22 or r3 == 33 or r4 == 44 or r5 == 55 or not r6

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
g = lambda a, b: a * 10 + b

assert by_name["add"](n, t() + 0) == 1
assert get()(n, t()) == 12
assert (lambda a, b: a * 10 + b)(n, t()) == 23
assert through(add) == 34
assert h.op(n, t() + 0) == 45
assert g(t(), n) == 66
s = "ab"
assert through_str(same)

# A function parameter called with a global reads it before a later argument's
# call runs, when a lambda is passed for it (#13011).
from typing import Callable

n = 0


def t() -> int:
    global n
    n += 1
    return n


def ap(op: Callable[[int, int], int]) -> int:
    return op(n, t() + 0)


assert ap(lambda a, c: a * 10 + c) == 11

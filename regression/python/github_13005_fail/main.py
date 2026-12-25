# The function an attribute holds is read before the arguments run (#13005).
from typing import Callable


def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


class H:

    def __init__(self, op: Callable[[int, int], int]) -> None:
        self.op = op


h = H(add)


def t() -> int:
    h.op = sub
    return 1


assert h.op(5, t() + 0) == 4

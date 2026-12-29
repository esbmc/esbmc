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


assert h.op(5, t() + 0) == 6
assert h.op(5, 1) == 4
h.op = add
assert h.op(t(), 5) == 6
h.op = add
i = 0
while h.op(5, t()) > 4:
    i += 1
assert i == 1

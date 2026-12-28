# Each call reads the function its attribute holds before the arguments (#13005).
from typing import Callable


def add(a: int, b: int) -> int:
    return a + b


def sub(a: int, b: int) -> int:
    return a - b


class H:

    def __init__(self, op: Callable[[int, int], int]) -> None:
        self.op = op


class M:

    def __init__(self) -> None:
        self.act = self.plus

    def plus(self, a: int, b: int) -> int:
        return a + b

    def minus(self, a: int, b: int) -> int:
        return a - b

    def swap(self) -> int:
        self.act = self.minus
        return 1

    def run(self) -> int:
        return self.act(5, self.swap())


h = H(add)


def t() -> int:
    h.op = sub
    return 1


m = M()
assert m.run() == 6
assert m.run() == 4
xs = [h.op(5, t()) for i in range(2)]
assert xs == [6, 4]
h.op = add
x = h.op(5, t()) if xs[0] == 6 else 0
assert x == 6
h = H(add)
other = H(sub)
assert h.op(5, 1 if (h := other) is not None else 0) == 6
assert h.op(5, 1) == 4

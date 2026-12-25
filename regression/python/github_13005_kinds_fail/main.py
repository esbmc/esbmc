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
xs = [h.op(5, t()) for i in range(2)]
assert m.run() == 4 or xs[0] == 4

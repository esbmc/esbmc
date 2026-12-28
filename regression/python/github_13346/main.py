n = 0


def t() -> int:
    global n
    n = n + 2
    return n


class C:

    def __init__(self, x: int = 0, *, a: int, b: int = 7) -> None:
        self.v = a
        self.w = b
        self.x = x

    def total(self) -> int:
        return self.v + self.w + self.x


assert C(a=t()).v == 2
assert C(1, a=t()).total() == 12
assert C(b=t(), a=t()).w == 6
assert n == 8

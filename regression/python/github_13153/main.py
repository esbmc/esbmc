class P:

    def __init__(self) -> None:
        self.t = (3, 0)


p = P()


def rebind() -> int:
    p.t = (8, 8)
    return 0


assert True if p.t == (3, rebind()) else False
assert p.t == (8, 8)

n = 0


def t() -> int:
    global n
    n += 1
    return n


x = 1 if 0 <= max(t(), t()) <= 9 else 2
assert x == 1 and n == 2

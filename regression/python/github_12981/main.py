c = 0


def t() -> int:
    global c
    c += 1
    return c


y = [t()][0]
assert c == 1
assert y == 1
z = [t(), t()][1]
assert c == 3
assert z == 3


def f() -> None:
    w: int = [t()][0]
    assert c == 4
    assert w == 4


f()

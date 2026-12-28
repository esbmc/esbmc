def f(c: bool) -> float:
    w = [1, 2] if c else [1.5]
    return w[0] * 2


def g(c: bool) -> bool:
    x = [1, 2]
    y = [1.5]
    w = x if c else y
    return w[0] == 1.5


def h(c: bool) -> int:
    w = [1, 2] if c else [3]
    return w[0] + len(w)


assert f(False) == 3.0
assert f(True) == 2
assert g(False) and not g(True)
assert h(False) == 4 and h(True) == 3

def f(t: tuple, a: int, b: int) -> tuple:
    return t[a:b]


assert f((1, 2, 3, 4), 1, 3) == (2, 3)
assert f((1, 2, 3, 4), 3, 1) == ()

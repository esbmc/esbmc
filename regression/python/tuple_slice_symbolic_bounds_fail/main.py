def f(t: tuple, a: int, b: int) -> tuple:
    return t[a:b]


assert len(f((1, 2, 3, 4), 1, 3)) == 2
assert len(f((1, 2, 3, 4), 3, 1)) == 1

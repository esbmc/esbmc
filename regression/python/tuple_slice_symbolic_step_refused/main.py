def f(t: tuple, s: int) -> tuple:
    return t[::s]


assert f((1, 2, 3, 4), 2) == (1, 3)

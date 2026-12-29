def f(t: list, s: int) -> list:
    return t[::s]


try:
    f([1, 2], 0)
    assert False
except ValueError:
    pass

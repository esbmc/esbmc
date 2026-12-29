def f(n: int) -> tuple:
    return tuple([1] * n)


try:
    assert f(2) == (1, 1), "size"
except ValueError:
    pass

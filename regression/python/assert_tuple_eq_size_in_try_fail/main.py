def f(n: int) -> tuple:
    return tuple([1] * n)


try:
    assert f(3) == (1, 1), "size"
except ValueError:
    pass

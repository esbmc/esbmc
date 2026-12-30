def f(n: int) -> tuple:
    return tuple([1] * n)


assert f(2) == (1, 1)
assert f(1) == (1, )

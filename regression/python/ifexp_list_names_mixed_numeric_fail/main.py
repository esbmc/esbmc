def f(c: bool) -> float:
    x = [1, 2]
    y = [1.5]
    w = x if c else y
    return w[0] * 2


assert f(False) == 2

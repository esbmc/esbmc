def f(c: bool) -> float:
    w = [1, 2] if c else [1.5]
    return w[0] * 2


assert f(False) == 2

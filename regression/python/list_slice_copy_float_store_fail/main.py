def f(x: list[float]) -> list[float]:
    w = x[:]
    w[0] = w[0] * 3.0
    return w


x = [1.0, 2.0]
assert f(x) == [3.0, 2.0]
assert x == [3.0, 2.0]

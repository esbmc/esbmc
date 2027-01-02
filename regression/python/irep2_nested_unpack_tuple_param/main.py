def f(t: tuple) -> int:
    (a, b), c = t
    return a + b + c


assert f(([1, 2], 3)) == 6

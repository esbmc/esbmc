def f(t: tuple, n: int) -> int:
    s = 0
    for x in t[:n]:
        s += x
    return s


assert f((1, 2, 3), 2) == 3

def f(t: tuple, n: int) -> tuple:
    return t[n:]


assert f((1, "a", 2.5), 1) == ("a", 2.5)

def f(c: bool, y: float):
    x = 2.5 if c else "s"
    z = 1 if c else "t"
    return y + z


f(True, 1.5)

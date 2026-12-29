def f(c: bool):
    z = 1 if c else "7.5"
    w = float(z)
    assert w == 8.5


f(False)

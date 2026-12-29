def f(c: bool):
    z = 1 if c else "t"
    assert z == 1.5


f(True)

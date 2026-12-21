if nondet_bool():
    x = 1
    y = x + 1.5
    assert y == 2.5
    z = x - 0.5
    assert z == 0.5
else:
    x = "a"

if nondet_bool():
    x = 1
    y = x + 1.5
    assert y == 3.5
else:
    x = "a"

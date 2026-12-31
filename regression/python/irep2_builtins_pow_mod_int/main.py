assert pow(2, 3, 5) == 3
try:
    pow(2.0, 3, 5)
    assert False
except TypeError:
    pass

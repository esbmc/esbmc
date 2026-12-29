try:
    r = list(range(2.5))
    assert False
except TypeError:
    pass

x = 1.5
try:
    n = len(range(0, 4, x))
    assert False
except TypeError:
    pass

assert list(range(3)) == [0, 1, 2]
assert len(range(1, 7, 2)) == 3

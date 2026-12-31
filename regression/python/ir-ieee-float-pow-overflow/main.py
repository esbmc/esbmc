inf = float("inf")
a = inf ** 2
assert a == inf
b = 1e200 ** 1.5
assert b > 0.0
try:
    c = 10.0 ** 400
    assert False
except OverflowError:
    pass
d = 0.1 ** 400
assert d == 0.0
e = 2 ** -3
assert e == 0.125

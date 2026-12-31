x = 1
try:
    s = "{} {0}".format(x)
    assert False
except ValueError:
    pass

try:
    s = "{0} {}".format(1, 2)
    assert False
except ValueError:
    pass

assert "{0} {0}".format(x) == "1 1"
assert "{} {}".format(1, 2) == "1 2"
assert "{} {k}".format(1, k=2) == "1 2"
assert "{1} {k}".format(1, 2, k=3) == "2 3"

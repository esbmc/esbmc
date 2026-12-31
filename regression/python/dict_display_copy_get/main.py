d = {1: 2}.copy()
d[3] = 4
assert len(d) == 2
assert d[1] == 2
x = {1: 2}.get(1)
assert x == 2
y = {"a": 5}.pop("a")
assert y == 5

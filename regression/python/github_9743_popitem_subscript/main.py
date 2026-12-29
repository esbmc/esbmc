x = {2: "s"}
k = x.popitem()[0]
assert k == 2
assert len(x) == 0

y = {"a": 1, "b": 2}
v = y.popitem()[1]
assert v == 2
assert len(y) == 1

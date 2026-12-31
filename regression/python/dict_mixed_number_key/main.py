d = {1: 5, 2: 6}
assert 2.0 in d
assert 3.0 not in d
assert d[1.0] == 5
assert d.get(True) == 5
assert d.get(3.0) is None

d[2.0] = 8
assert len(d) == 2
assert d[2] == 8

d.setdefault(1.0, 9)
assert d[1] == 5
assert d.pop(2.0) == 8
del d[True]
assert len(d) == 0

e = {"a": 1, 2.0: 3}
assert e[2] == 3
assert "a" in e

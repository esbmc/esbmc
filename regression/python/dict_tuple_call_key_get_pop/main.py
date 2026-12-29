d = {}
d[tuple([2, 3])] = 7
assert d.get(tuple([2, 3])) == 7
assert d.get(tuple([4]), 0) == 0
assert d.pop(tuple([2, 3])) == 7
assert len(d) == 0

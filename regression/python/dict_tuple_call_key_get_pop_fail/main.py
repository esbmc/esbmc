d = {}
d[tuple([2, 3])] = 7
assert d.pop(tuple([2, 3])) == 7
assert len(d) == 1

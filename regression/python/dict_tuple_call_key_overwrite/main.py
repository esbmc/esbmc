d = {}
d[tuple([2, 3])] = 7
d[tuple([2, 3])] = 8
assert len(d) == 1
assert d[tuple([2, 3])] == 8
del d[tuple([2, 3])]
assert len(d) == 0

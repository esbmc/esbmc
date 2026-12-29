d = {}
d[tuple([2, 3])] = 7
d[tuple([2, 3])] = 8
assert len(d) == 2

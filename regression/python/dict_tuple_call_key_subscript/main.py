d = {}
d[tuple([1])] = 6
d[tuple([2, 3])] = 7
assert d[tuple([2, 3])] == 7
assert d[tuple([1])] == 6

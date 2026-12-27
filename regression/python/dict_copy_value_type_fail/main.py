e = {1: 2}
d = e.copy()
d[3] = 4
assert d[1] + d[3] != 6

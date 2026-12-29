d = {}
for t in [tuple([1]), tuple([2, 3])]:
    d[t] = len(t)
assert d[tuple([2, 3])] == 1

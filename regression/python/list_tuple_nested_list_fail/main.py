# The list in the tuple is still known when the tuple is read from its list.
T = [(["a", "bc"], 1), (["de"], 2)]
q = T[0]
assert len(q[0][0]) == 1
n = 0
for r in T:
    n += len(r[0][0]) * r[1]
assert n == 6

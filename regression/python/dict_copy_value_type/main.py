e = {1: 2}
d = e.copy()
d[3] = 4
assert d[1] + d[3] == 6
assert len(e) == 1 and len(d) == 2

s = {"a": [2]}
t = s.copy()
assert len(t["a"]) == 1

m = {1: 2}
n = m.copy()
n[3] = "x"
assert n[3] == "x"

u = {1: 2}
v = u.copy()
v.update({3: "x"})
assert v[3] == "x"

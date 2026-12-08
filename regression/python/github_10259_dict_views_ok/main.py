d = {"a": 1, "b": 2}
for k in d:
    d[k] = d[k] * 2
assert d["a"] == 2 and d["b"] == 4

e = {"a": 1, "b": 2}
for v in e.values():
    e["c"] = 3
    break
assert len(e) == 3

f = {"a": 1, "b": 2}
n = 0
for v in f.values():
    if v == 5:
        break
    n += v
else:
    n += 10
assert n == 13

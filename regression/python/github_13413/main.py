from collections import defaultdict

d = defaultdict(int)
x = d["k"]
assert x == 0

e = defaultdict(float)
y = e["b"]
assert y == 0.0

b = defaultdict(bool)
t = b["c"]
assert not t

f = {}
f["s"] = str(12)
s = f["s"]
assert s == "12"

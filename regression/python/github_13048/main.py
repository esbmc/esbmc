from collections import defaultdict

a = b = defaultdict(int)
b["x"] += 1
assert b["x"] == 1
assert a["x"] == 1

c = d = defaultdict(list)
d["k"].append(3)
assert c["k"] == [3]

e = defaultdict(int)
f = e
f["y"] += 2
assert e["y"] == 2

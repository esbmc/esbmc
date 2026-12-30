d = {}
t = ("ab", "c")
for k in t:
    d[k] = len(k)
assert d["ab"] + d["c"] == 3

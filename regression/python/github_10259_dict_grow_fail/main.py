d = {"a": 1, "b": 2}
n = 0
for v in d.values():
    if n == 0:
        d["z"] = 3
    n += 1
assert n == 2

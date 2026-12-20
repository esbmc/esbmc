d = {"a": 1, "b": 2}
n = 0
for v in d.values():
    n += 1
    if n == 2:
        d["c"] = 3

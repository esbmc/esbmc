d = {"a": 1, "b": 2}
n = 0
for v in d.values():
    if n == 0:
        del d["b"]
    n += 1
assert n == 1

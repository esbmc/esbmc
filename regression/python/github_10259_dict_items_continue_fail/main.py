d = {"a": 1, "b": 2}
n = 0
for k, v in d.items():
    if n == 0:
        del d["b"]
        n += 1
        continue
    n += 1
assert n == 1

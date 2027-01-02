def names() -> dict[str, bool]:
    return {"a": True, "b": False}


def ids() -> dict[int, str]:
    return {7: "x"}


d = names()
e = {}
for k in d.keys():
    e[k] = 3
assert e["a"] == 3

c = {k: 1 for k in d.keys()}
assert len(c) == 2 and c["b"] == 1

n = ids()
m = {k: 2 for k in n.keys()}
assert m[7] == 3

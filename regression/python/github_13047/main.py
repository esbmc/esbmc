t = {"k": [1, 2]}
f = t
assert f["k"][1] == 2
f["z"] = [3]
assert t["z"] == [3]


def g() -> int:
    u = {"k": [4, 5]}
    h = u
    return h["k"][0]


assert g() == 4

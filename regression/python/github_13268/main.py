q = {"k": (1, "s")}
p = q
assert p["k"][1] == "s"
assert p["k"][0] == 1


def read() -> int:
    d = {"a": (2, 3)}
    e = d
    t = e["a"]
    return t[0] + t[1]


assert read() == 5

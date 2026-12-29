d = {}
d["a"] = "s"
d["a"] = 1.5
d["b"] = "t"
d["b"] = 2
assert d["b"] / d["a"] > 1.4

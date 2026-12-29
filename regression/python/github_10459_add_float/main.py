# Issue #10459: + and - on a dynamically-typed value that holds a float
d = {}
d["a"] = "s"
d["a"] = 1.5
d["b"] = "s"
d["b"] = 2.5
d["i"] = "s"
d["i"] = 2

assert d["a"] + 1 == 2.5
assert 1 + d["a"] == 2.5
assert d["a"] - 1 == 0.5
assert 1 - d["a"] == -0.5
assert d["a"] + 1.25 == 2.75
assert 1.25 + d["a"] == 2.75
assert d["a"] - 0.5 == 1.0
assert 0.5 - d["a"] == -1.0
assert d["a"] + d["b"] == 4.0
assert d["b"] - d["a"] == 1.0
assert d["i"] + 1 == 3
assert d["i"] - 1 == 1
assert d["i"] + 0.5 == 2.5
assert d["i"] + d["a"] == 3.5
assert d["a"] - d["i"] == -0.5

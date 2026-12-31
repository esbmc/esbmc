# Issue #10459: a wrong difference of a float tag and a tag is caught
d = {}
d["a"] = "s"
d["a"] = 1.5
d["b"] = "s"
d["b"] = 2.5
assert d["b"] - d["a"] == 2.0

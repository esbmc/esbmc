d = {}
d["a"] = "s"
d["a"] = 1.5
assert d["a"] / 2 == 0.75
assert 3 / d["a"] == 2.0
d["b"] = "t"
d["b"] = 2
assert d["a"] / d["b"] == 0.75
assert d["b"] / d["a"] > 1.3
d["c"] = "u"
d["c"] = 0.0
try:
    1 / d["c"]
    assert False
except ZeroDivisionError:
    pass

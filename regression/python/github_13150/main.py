d = {"a": 2}
assert (d, 0) == ({"a": 2}, 0)
assert (d, 0) != ({"a": 3}, 0)
d["b"] = 1
assert (0, d) == (0, {"a": 2, "b": 1})

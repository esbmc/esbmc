# setdefault stores 2.5 among int values, which are read back as ints.
s = {"a": 1}
assert s.setdefault("b", 2.5) == 2.5
assert s["b"] == 2.5

b = {"a": True}
assert b.get("x", 5) == 5
assert b.get("a", 5) == 1
assert b.get("x", 2.5) == 2.5
assert b.pop("x", 5) == 5

f = {"a": 1.5}
assert f.setdefault("b", 2) == 2
assert f["b"] == 2
assert f.setdefault("c", True) == 1
assert f["c"] == 1

n = {"a": 1}
assert n.setdefault("b", True) == 1
assert n["b"] == 1

b = {"a": True}
assert b.get("a", 5) == 1
assert b.get("x", 5) == 1

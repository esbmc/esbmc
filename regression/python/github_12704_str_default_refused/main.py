# No type holds both a str and an int, and the default would be stored as one.
d = {"a": "s"}
assert d.get("x", 5) == 5

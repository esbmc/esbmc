# A dict that is not a constant is true when it holds a key.
d: dict[str, int] = {}
d["a"] = 1
assert d

w = None
s = "0" * (w or 1)
assert s == "0"
assert len("ab" * (None or w or 2)) == 4
x = w or 3
assert x + 1 == 4
assert (w or None) is None

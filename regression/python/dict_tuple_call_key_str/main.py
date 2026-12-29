d = {}
d[tuple(["a", "bcdefghijk"])] = 1
d[tuple(["a", "b"])] = 2
assert d[tuple(["a", "bcdefghijk"])] == 1
assert d[tuple(["a", "b"])] == 2

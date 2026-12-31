l = [1, "a"]
l.extend(l)
assert len(l) == 3

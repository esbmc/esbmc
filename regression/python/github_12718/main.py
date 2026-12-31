# l.extend(l) appends the elements l held before the call.
l = [1, "a"]
l.extend(l)
assert len(l) == 4

m = [1, 2.5]
m.extend(m)
assert len(m) == 4

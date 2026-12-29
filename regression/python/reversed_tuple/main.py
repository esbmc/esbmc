t = reversed((1, 2))
assert list(t) == [2, 1]
assert list(reversed((1, 2))) == [2, 1]
u = (1, 2, 3)
assert list(reversed(u)) == [3, 2, 1]
assert list(reversed((1.5, 2.5))) == [2.5, 1.5]
assert list(reversed(("a", "b"))) == ["b", "a"]
assert list(reversed(((1, 2), (3, 4)))) == [(3, 4), (1, 2)]
assert u == (1, 2, 3)

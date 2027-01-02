pairs = [(1, 2), (1, 3)]
pairs.append((4, 5))
built = dict(pairs)
assert built == {1: 3, 4: 5}
assert dict(enumerate(["a", "b"]))[1] == "b"

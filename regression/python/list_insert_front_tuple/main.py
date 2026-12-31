out = [(1, 2), (3, 4)]
out.insert(0, "a")
out.insert(2, "b")
assert out[0] == "a"
assert out[1] == (1, 2)
assert out[2] == "b"
assert out[3] == (3, 4)

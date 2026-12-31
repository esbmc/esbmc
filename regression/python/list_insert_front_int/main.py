out = [(1, 2)]
out.insert(0, 5)
assert out[0] == 5
assert out[1] == (1, 2)

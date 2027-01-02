xs = []
xs.append((1, 2))
xs.append((3, 4))
assert len(xs) == 2
assert xs[0][1] == 2
assert xs[1][0] == 3
assert xs[1][1] == 5

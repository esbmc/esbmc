xs = [None] * 3
xs[1] = 3
xs[2] = "s"
assert xs[0] is None
assert xs[1] == 3
assert xs[2] == "s"

ys = [None]
ys[0] = 2.5
assert ys[0] > 2

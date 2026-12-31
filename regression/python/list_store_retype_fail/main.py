xs = [1, 2]
xs[0] = True
assert isinstance(xs[0], bool)
ys = [1.5, 2.5]
ys[0] = 7
assert ys[0] == 7.0
zs = [1, 2]
zs[0] = 2.5
assert zs[0] == 3.5

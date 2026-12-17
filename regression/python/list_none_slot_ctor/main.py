class A:
    def __init__(self, v):
        self.v = v


xs = [None, None]
xs[1] = A(3)
assert xs[0] is None
assert xs[1] is not None
assert xs[1].v == 3
xs[1].v = 9
ys = xs
assert ys[1].v == 9

zs = [None] * 2
zs[0] = A(1)
zs[0] = A(4)
assert zs[0].v == 4

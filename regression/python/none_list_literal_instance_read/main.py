class A:
    def __init__(self, v):
        self.v = v

xs = [None, None]
xs[1] = A(3)
n = xs[1]
assert n.v == 3

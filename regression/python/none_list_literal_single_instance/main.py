class A:
    def __init__(self, v):
        self.v = v

xs = [None]
xs[0] = A(3)
n = xs[0]
assert n.v == 3

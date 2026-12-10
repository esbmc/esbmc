class A:
    def __init__(self, v):
        self.v = v


xs = [None, None]
xs[1] = A(3)
assert xs[1].v == 4

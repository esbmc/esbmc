class P:
    def __init__(self, a, b):
        self.t = (a, a + 1)

p = P(1, 0)
x, y = p.t
assert x + y == 4

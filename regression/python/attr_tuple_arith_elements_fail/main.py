class P:
    def __init__(self, a, b):
        self.t = (a / b, a // b, a * 2.5, a - b)

p = P(7, 2)
x, y, z, w = p.t
assert y == 4

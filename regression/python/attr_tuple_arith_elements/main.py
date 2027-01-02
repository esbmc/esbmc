class P:
    def __init__(self, a, b):
        self.t = (a / b, a // b, a * 2.5, a - b)

p = P(7, 2)
x, y, z, w = p.t
assert x == 3.5 and y == 3 and z == 17.5 and w == 5

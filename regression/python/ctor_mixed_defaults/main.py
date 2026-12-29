class A:
    def __init__(self, a, b="x", c=2):
        self.a = a
        self.b = b
        self.c = c


class C:
    pass


x = A(1)
y = A("s", 3)
z = A(1.5, "y", 0.5)
assert x.b == "x" and x.c == 2
assert y.b == 3 and y.c == 2
assert z.c == 0.5
assert isinstance(y, A) and not isinstance(C(), A)

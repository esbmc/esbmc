class Op:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def compute(self):
        return self.a + self.b


op1 = Op(1, 2)
if nondet_bool():
    r1 = op1.compute()
else:
    r1 = None
assert r1 == 3 or r1 is None

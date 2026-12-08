import _sv_verifier


class Op:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def compute(self):
        return self.a + self.b


o1 = Op(1, 2)
o2 = Op("x", "y")
if _sv_verifier.nondet_bool():
    r1 = o1.compute()
else:
    r1 = o2.compute()
assert r1 == 3

import _sv_verifier


class Op:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def compute(self):
        return self.a * self.b


o1 = Op(2, 3)
o2 = Op(4, 5)
if _sv_verifier.nondet_bool():
    r1 = o1.compute()
else:
    r1 = o2.compute()
assert r1 == 6 or r1 == 20

import _sv_verifier


class Op:
    def __init__(self, a, b):
        self.a = a
        self.b = b
        self.result = None

    def compute(self):
        self.result = self.a + self.b
        return self.result


o1 = Op(1, 2)
o2 = Op("x", "y")
if _sv_verifier.nondet_bool():
    r1 = o1.compute()
else:
    r1 = o2.compute()
_sv_verifier.check_type(r1, int)

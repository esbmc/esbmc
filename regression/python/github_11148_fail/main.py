import _sv_verifier


class C:
    def __init__(self, v):
        if v:
            self.v = v


v = "s" if _sv_verifier.nondet_bool() else 1
c = C(v)
assert c.v == 1

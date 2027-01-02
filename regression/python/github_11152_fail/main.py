import _sv_verifier


class A:
    def __init__(self, v):
        self.a = v


class B(A):
    def func(self):
        return self.a


class C(B):
    def __init__(self, v):
        self.v = v


b = C(1) if _sv_verifier.nondet_bool() else B(1)
c = b.func()
assert c == 1

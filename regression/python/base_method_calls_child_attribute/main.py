import _sv_verifier


class A:
    def func(self):
        return self.child()


class B(A):
    def __init__(self):
        self.child = self.f

    def f(self):
        return "b"


class C(A):
    def __init__(self):
        self.child = self.f

    def f(self):
        return 42


o = B() if _sv_verifier.nondet_bool() else C()
d = o.func()
assert d == "b" or d == 42

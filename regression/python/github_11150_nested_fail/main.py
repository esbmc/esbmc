import _sv_verifier


class B:
    def __init__(self):
        self.s = " s "


class A:
    def __init__(self):
        self.b = B()

    def func(self):
        return self.b.s.strip()


a = A()
if _sv_verifier.nondet_bool():
    a.b.s = " t "
else:
    a.b.s = 1
b = a.func()

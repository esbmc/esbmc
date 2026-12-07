import _sv_verifier


class A:
    def __init__(self):
        self.b = " s "

    def func(self):
        return self.b.strip()


a = A()
if _sv_verifier.nondet_bool():
    a.b = " t "
else:
    a.b = 1
if isinstance(a.b, str):
    assert a.func() == "s"

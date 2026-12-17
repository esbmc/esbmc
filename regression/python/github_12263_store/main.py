import random


class B:
    def funcb(self):
        self.smth = self.func

    def func(self):
        return 42


class A(B):
    def func(self):
        return "a"


c = random.randint(0, 1) == 1
o = A() if c else B()
o.funcb()
r = o.smth()
if isinstance(o, A):
    assert r == "a"
else:
    assert r == 42

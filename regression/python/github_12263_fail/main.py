import random


class B:
    def funcb(self):
        self.smth = self.func

    def func(self):
        return 42


class A(B):
    def func(self):
        return "a"


o = A() if random.randint(0, 1) == 1 else B()
o.funcb()
r = o.smth()
assert r == 7

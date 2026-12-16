import random


class B:
    def run(self):
        return self.func()

    def func(self):
        return 42


class A(B):
    def func(self):
        return 7


c = random.randint(0, 1) == 1
o = A() if c else B()
r = o.run()
assert r == 0

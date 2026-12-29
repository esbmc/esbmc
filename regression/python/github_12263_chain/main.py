import random


class B:
    def run(self):
        return self.step() + self.step()

    def step(*args):
        return 1

    def func(self):
        return 42


class A(B):
    def func(self):
        return 7


c = random.randint(0, 1) == 1
o = A() if c else B()
r = o.run()
if isinstance(o, A):
    assert r == 2
else:
    assert r == 2

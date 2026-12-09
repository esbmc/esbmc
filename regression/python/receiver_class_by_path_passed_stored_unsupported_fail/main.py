import random


class A:
    def func(self):
        return 1


class B(A):
    def func(self):
        return 2


class H:
    pass


h = H()


def call(x):
    h.v = x
    return x.func()


a = A() if random.random() < 0.5 else B()
r = call(a)
assert r == 1 or r == 2

import random


class A:
    def func(self):
        return 1


class B:
    def func(self):
        return "b"


def call(x):
    return x.func()


a = A() if random.random() < 0.5 else B()
r = call(a)
assert r == 1 or r == "b"

import random


def f():
    return "a"


def g():
    return 1


d = {"a": f, 1: g}
key = "a" if random.random() < 0.5 else 1
r = d[key]()
if key == "a":
    assert r == "a"
else:
    assert r == 2

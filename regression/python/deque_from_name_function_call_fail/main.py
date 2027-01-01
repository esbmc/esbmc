from collections import deque


def f():
    return 1


def g():
    return 2


l = [g, f]
d = deque(l)
assert d[1]() == 2

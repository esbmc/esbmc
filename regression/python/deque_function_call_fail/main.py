from collections import deque


def f():
    return 1


def g():
    return 2


d = deque([g])
assert d[0]() == 3

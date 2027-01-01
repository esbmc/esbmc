from collections import deque


def g():
    return 2


d = deque([g])
assert d[0]() == 2

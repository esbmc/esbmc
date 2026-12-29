n = 1


def bump():
    global n
    n = 10
    return 0


def add(k):
    return lambda x: x + k


def both(p):
    return lambda q: p and q


def lt(k):
    return lambda x: x < k


assert add(n)(bump()) == 1
assert both(True)(3) == 3
assert lt(3)(2)
assert lt(3.5)(2.5)
assert not lt(3)(3.5)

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


assert both(True)(3) != 1
assert add(n)(bump()) == 10

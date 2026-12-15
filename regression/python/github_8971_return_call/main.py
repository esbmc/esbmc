def add(x, y):
    return x + y


def pick(x, twice):
    if twice:
        return x + x
    return x


def run(c):
    if c:
        x, y = 1, 2
    else:
        x, y = "a", "b"
    return add(x, y)


def run_pick(c):
    if c:
        v = 3
    else:
        v = "s"
    return pick(v, c)


assert run(True) == 3
assert run(False) == "ab"
assert run_pick(True) == 6
assert run_pick(False) == "s"

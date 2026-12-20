replace = True


def inner():
    return 42


def dec(f):
    if replace:
        return inner()
    return f


@dec
def g(x: int) -> int:
    return x + 1


a = g(1)
assert a == 2

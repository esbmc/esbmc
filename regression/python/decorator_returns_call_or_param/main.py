import random

replace = random.random() < 0.5


def inner():
    return 42


def dec(f):
    if replace:
        return inner()
    return f


@dec
def g(x: int) -> int:
    return x + 1


try:
    a = g(1)
    assert not replace and a == 2
except TypeError:
    assert replace

import lib
from lib import f as g

lib.f(3)
assert not g("ab")


def f(x):
    return False

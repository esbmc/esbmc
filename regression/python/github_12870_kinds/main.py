# A star import and an import in a `try` rebind too, and a name read inside a
# function means the import.
def f():
    return 1


def g(x=f()):
    return x


def local(f):
    return f


class C:

    def f(self):
        return 8


old = f
from lib import *

assert (old(), f(), g(), local(7)) == (1, 2, 1, 7)
assert C().f() == 8


def h():
    return 4


def h():
    return 5


def k():
    return h()


try:
    from lib import f as h
except ImportError:
    pass

assert k() == 2


def m():
    return 6


try:
    from no_such_module_12870 import m
except ImportError:
    pass

assert m() == 6

try:
    n = m()
except ImportError:
    pass

assert n == 6

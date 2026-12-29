def f():
    return 1


def g():
    return f()


x = g()
from lib import f

assert (x, g()) == (1, 2)

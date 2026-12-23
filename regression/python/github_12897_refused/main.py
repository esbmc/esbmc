# `g` runs before and after `f` is rebound, so its read means either import.
from one import f


def g():
    return f()


x = g()
from two import f

assert (x, g()) == (1, 2)

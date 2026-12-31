# `g` runs before and after `f` is rebound, so its read means either def.
def f():
    return 1


def g():
    return f()


x = g()


def f():
    return 2


assert (x, g()) == (1, 2)

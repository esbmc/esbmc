# `global` makes the import rebind the def for the whole module.
def f():
    return 1


def g():
    global f
    from lib import f


g()
assert f() == 1

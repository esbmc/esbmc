# pick is rebound after a is bound, so a holds what the def pick returned.
def f():
    return "a"


def g():
    return 1


def pick(c):
    if c:
        return f
    return g


c = nondet_bool()
a = pick(c)
pick = g
r = a()
if c:
    assert r == "a"
else:
    assert r == 1

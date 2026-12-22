# The names of a nested lambda and comprehension do not make `f` local to `g`.
def f():
    return 1


def g():
    k = lambda f: f
    s = [f for f in (1, 2)]
    return f()


x = g()
from lib import f

assert x == 1

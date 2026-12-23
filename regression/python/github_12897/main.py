# The second import binds `f` last. A read before it calls one's `f`, and a
# function that runs after it calls two's.
from one import f

old = f
x = f()


def g():
    return f()


from two import f

assert x == 1
assert old() == 1
assert f() == 2
assert g() == 2

# A call runs the function an assignment bound the name to last (#12948).
def f():
    return 1


x = f()
f = lambda: 5


def g():
    return 6


def h():
    return 1


y = h()
h = g


def later():
    return f() + h()


z = later()
assert x == 1
assert y == 1
assert z == 11
assert f() == 5
assert h() == 6

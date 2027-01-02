# get() returns ident, which returns its argument: the call of the call is a
# call of h or k (#8961).
def h():
    return 2


def k():
    return 5


def ident(a):
    return a


def get():
    return ident


c = nondet_bool()
r = get()(h if c else k)()
assert r == 2 or r == 5
assert c or r == 5

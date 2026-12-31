import lib


def t():
    from lib import half as h
    return h(2.5)


def u():
    from lib import half as h
    return h(4.5)


assert lib.half(2.5) == 1.25
assert t() == 1.25
assert u() == 2.25

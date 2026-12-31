import lib


def t():
    from lib import half as h
    return h(2.5)


def u():
    from other import half as h
    return h(4)


u()
assert lib.half(2.5) == 1.25

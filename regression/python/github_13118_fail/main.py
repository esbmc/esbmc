import lib


def t():
    from lib import f as g
    return g("ab")


lib.f(3)
assert not t()

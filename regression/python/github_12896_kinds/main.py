# An alias, a module, a keyword argument and a nested def read the import too.
def h():
    return 1


def lib():
    return 3


def two(a):
    return a


def alias():
    from lib import f as h
    return h()


def module():
    import lib
    return lib.f()


def keywords():
    from lib import f, two
    return two(b=5, a=f())


def outer():
    from lib import f as h

    def inner():
        return h()

    return inner()


assert (alias(), module(), keywords(), outer()) == (2, 2, 10, 2)
assert (h(), lib(), two(4)) == (1, 3, 4)

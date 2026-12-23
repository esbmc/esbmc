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


def guarded():
    try:
        from lib import f
    except ImportError:

        def f():
            return 1

    return f()


def add(x):
    return 1


def assigned():
    from lib import add
    return add(1)


def math():
    import math
    return math.floor(2.5)


assert (alias(), module(), keywords(), outer()) == (2, 2, 10, 2)
assert (h(), lib(), two(4)) == (1, 3, 4)
assert (guarded(), assigned(), math()) == (2, 2, 2)

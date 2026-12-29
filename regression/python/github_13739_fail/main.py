# #13739: a nested `global level` reads the module's 5, not the enclosing 7.
level = 5


def outer() -> int:
    level = 7

    def inner() -> int:
        global level
        return level

    return inner()


assert outer() == 7

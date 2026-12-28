# #13739: a nested `global c` stores into the module's list, not the local int.
c = [1, 2]


def first(xs: list[int]) -> int:
    return xs[0]


def outer() -> int:
    c = 5

    def inner() -> None:
        global c
        c[0] = 9

    inner()
    return c


assert outer() == 5
assert first(c) == 9

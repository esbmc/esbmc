t = tuple(x for x in (1, 2))
assert t < (1, 3)
assert (1, 3) > t

u = tuple([1, 2])
assert u <= (1, 2)
assert u >= (1, 1)


def f(x: int) -> bool:
    return tuple([x, 2]) < (5, 0)


assert f(4)
assert not f(5)

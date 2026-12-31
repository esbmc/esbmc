def normalize(axis, ndim):
    if type(axis) not in (tuple, list):
        axis = [axis]
    shifted = [a + ndim if a < 0 else a for a in axis]
    axis = tuple(shifted)
    return axis


def shift(axis, n):
    axis = [axis]
    axis = tuple(a + n for a in axis)
    return axis


assert normalize(-1, 3) == (2, )
assert normalize(0, 2) == (0, )
assert shift(1, 3) == (4, )

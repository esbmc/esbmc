def wrap(axis):
    axis = [axis]
    return axis


def pair(axis):
    axis = (axis, axis)
    return axis


def wrap_int(axis: int):
    axis = [axis]
    axis = tuple(axis)
    return axis


assert wrap(1) == [1]
assert pair(2) == (2, 2)
assert wrap_int(3) == (3, )

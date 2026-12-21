def f(axis):
    axis = [axis]
    return tuple(a for a in axis)


def g(axis):
    axis = [axis, axis + 1]
    total = 0
    for a in axis:
        total += a
    return total


assert f(3) == (3,)
assert g(3) == 7

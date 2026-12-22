def f(axis):
    axis = [axis]
    return tuple(a for a in axis)


def g(axis):
    axis = [axis, axis + 1]
    total = 0
    for a in axis:
        total += a
    return total


t = f(3)
assert len(t) == 1 and t[0] == 3
assert g(3) == 7

def f(axis):
    if not isinstance(axis, (tuple, list)):
        axis = [axis]
    total = 0
    for a in axis:
        total += a
    return total + len(axis)


assert f(4) == 5

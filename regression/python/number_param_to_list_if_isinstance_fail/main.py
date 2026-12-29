def f(axis):
    if not isinstance(axis, (tuple, list)):
        axis = [axis]
    return len(axis)


assert f(0) == 2

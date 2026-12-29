def f(axis):
    try:
        axis = [axis]
    except TypeError:
        pass
    return axis[0]


assert f(7) == 0

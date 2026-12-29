def f(axis):
    try:
        axis = [axis]
    except TypeError:
        pass
    return len(axis)


assert f(0) == 1

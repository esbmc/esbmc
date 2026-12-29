def f(axis: float):
    if not isinstance(axis, (tuple, list)):
        try:
            axis = [axis]
        except TypeError:
            pass
    return len(axis)


assert f(2.5) == 1

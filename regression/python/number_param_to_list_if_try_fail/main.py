def f(axis: float):
    if not isinstance(axis, (tuple, list)):
        try:
            axis = [axis]
        except TypeError:
            pass
    return axis[0]


assert f(2.5) == 2.0

def g(x: int) -> int:
    if x == 0:
        raise TypeError("zero")
    return x


def f(axis):
    try:
        axis = [g(axis)]
    except TypeError:
        pass
    return axis


r = f(0)

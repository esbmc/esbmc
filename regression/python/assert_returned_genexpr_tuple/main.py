def f(a):
    t = tuple(x for x in a)
    return t


assert f([0]) == (0, )

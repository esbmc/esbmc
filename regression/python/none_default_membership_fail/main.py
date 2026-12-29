def f(x=None):
    return x in [None]


assert not f()

def f():
    return 1


def g():
    from .b import f
    return f()

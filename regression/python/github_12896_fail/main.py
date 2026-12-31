def f():
    return 1


def g():
    from lib import f
    return f()


assert g() == 1

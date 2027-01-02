# A function used as a value cannot be read through its module.
def f():
    return 1


def g():
    from lib import f
    k = f
    return k()


assert g() == 2

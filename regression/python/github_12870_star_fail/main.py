def f():
    return 1


def g():
    return f()


from lib import *

assert g() == 1

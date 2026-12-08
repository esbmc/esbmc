def g():
    return 1


def call(f):
    return f()


def h(flag):
    if flag:
        return call(g)
    return call(2)


try:
    h(False)
except TypeError:
    pass

assert h(True) == 1

try:
    call(2)
    assert False
except TypeError:
    pass

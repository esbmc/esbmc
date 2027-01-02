def g():
    return 1


def call(f):
    return f()


def h(flag):
    if flag:
        return call(g)
    return call(2)


h(False)

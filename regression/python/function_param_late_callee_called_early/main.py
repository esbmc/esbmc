def g(x):
    return x + 1


n = 1
try:
    apply(g, n)
    assert False
except NameError:
    pass


def apply(fn, x):
    return fn(x)


assert apply(g, 2) == 3

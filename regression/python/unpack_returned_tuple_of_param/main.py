def f(a):
    t = tuple(a)
    return t


x, = f([0])
assert x == 0

def gen():
    yield 1
    yield 2


g = gen()
try:
    a += next(g)
except NameError:
    a = next(g)
b = next(g)
c = next(g)

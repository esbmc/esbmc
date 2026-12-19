def gen():
    yield 1
    yield 2


g = gen()
try:
    a += next(g)
except NameError:
    a = next(g)
assert a == 1
b = next(g)
assert b == 2

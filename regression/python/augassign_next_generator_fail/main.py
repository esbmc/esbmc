def gen():
    yield 1
    yield 2


def total() -> int:
    h = gen()
    s = 5
    s += next(h)
    s -= next(h)
    return s


g = gen()
a = 10
a += next(g)
a *= next(g)
assert a == 20
assert total() == 4

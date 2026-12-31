def count(n: int):
    i = 0
    while i < n:
        yield i
        i += 1


def pair(n: int, step: int = 2):
    yield n
    yield n + step


def f(k: int) -> int:
    g = pair(k)
    a = next(g)
    b = next(g)
    return a + b


c = count(3)
x = next(c)
y = next(c)
assert x + y == 1
assert f(3) == 8

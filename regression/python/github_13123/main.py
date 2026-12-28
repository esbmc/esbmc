# github.com/esbmc/esbmc/issues/13123: the elements of a set display are
# compared by value, and each is evaluated once.
log = []


def g(x: int) -> int:
    log.append(x)
    return x


def distinct(a: int, b: int) -> int:
    return len({a, b, a + b})


s = {g(2), g(1), g(2)}
assert log == [2, 1, 2]
assert len(s) == 2

n = 1
t = {n, (n := 5)}
assert len(t) == 2
assert 1 in t and 5 in t

assert distinct(1, 1) == 2
assert distinct(1, 2) == 3
assert distinct(0, 0) == 1

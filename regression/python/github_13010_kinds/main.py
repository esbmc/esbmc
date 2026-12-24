n = 0


def t() -> int:
    global n
    n += 1
    return n


def add(a: int, b: int) -> int:
    return a + b


class K:

    def __init__(self) -> None:
        self.v = 1

    def m(self, a: int, b: int) -> int:
        return self.v + a + b


def in_return() -> bool:
    return 0 <= add(n, t()) <= 9


k = K()

n = 0
r = 0 <= add(n, t()) <= add(n, t()) <= 9
assert r and n == 2

# The second pair does not run when the first is false.
n = 0
r = 5 <= add(n, t()) <= add(n, t())
assert not r and n == 1

n = 0
r = 0 <= k.m(n, t()) <= 9
assert r and n == 1

n = 0
r = 0 <= add(a=n, b=t()) <= 9
assert r and n == 1

n = 0
if 0 <= add(n, t()) <= 9:
    n += 10
assert n == 11

n = 0
assert in_return() and n == 1

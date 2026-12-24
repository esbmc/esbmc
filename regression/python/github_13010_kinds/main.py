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
r = 0 <= max(t(), t()) <= 9
assert r and n == 2

n = 0
if 0 <= add(n, t()) <= 9:
    n += 10
assert n == 11

n = 0
assert in_return() and n == 1

# A term equal to the left operand is still its own call.
n = 0
r = t() <= t() <= 1
assert not r and n == 2

# Nothing is bound ahead of an arm or a test of a conditional expression.
n = 0
x = 1 if 0 <= add(n, t()) <= 9 else 2
assert x == 1 and n == 1

n = 0
x = 1 if n == 1 else (2 if add(n, t()) <= add(n, t()) <= 3 else 3)
assert x == 2 and n == 2


def first(a: str, b: int) -> str:
    return a


n = 0
s = "b"
x = 1 if "a" <= first(s, t()) <= "c" else 2
assert x == 1 and n == 1


def bump() -> int:
    global s
    s = "z"
    return 1


def is_b(a: str, b: int) -> bool:
    return a == "b"


checks = {"is_b": is_b}
makers = {"bump": bump}
assert 0 <= n <= checks["is_b"](s, makers["bump"]() + 0)
assert s == "z"

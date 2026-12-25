# A keyword-only argument is read before a later argument's call (#13024).
n = 0


def bump() -> int:
    global n
    n += 1
    return n


def f(*, a: int, b: int) -> int:
    return a * 10 + b


def g(p: int, *, a: int, b: int = 7) -> int:
    return p * 100 + a * 10 + b


class C:

    def __init__(self, *, v: int, w: int) -> None:
        self.v = v * 10 + w

    def m(self, *, a: int, b: int) -> int:
        return a * 10 + b


assert f(a=n, b=bump()) == 1
assert f(b=bump(), a=n) == 22
assert g(n, a=bump()) == 237
assert g(n, b=n, a=bump()) == 343
c = C(v=n, w=bump())
assert c.v == 45
assert c.m(a=n, b=bump()) == 56

s = "abc"


def rebind() -> int:
    global s
    s = "xyz"
    return 1


def h(*, a: str, b: int) -> bool:
    return a == "abc"


assert h(a=s, b=rebind())

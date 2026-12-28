# An argument is read before a comprehension in a later argument runs (#13025).
from collections import defaultdict

n = 0


def t() -> int:
    global n
    n += 1
    return n


def f(a: int, b: int) -> int:
    return a * 10 + b


assert f(n, len([t() for i in range(1)])) == 1
assert f(t(), sum([t() for i in range(1)])) == 23
assert f(b=n, a=len({t() for i in range(1)})) == 13
assert f(n, f(n, sum(t() for i in range(1)))) == 85
assert f(n, any(t() > 5 for i in range(1))) == 51

k = 3
assert f(k, sum([(k := 7) for i in range(1)])) == 37


class P:

    def __init__(self) -> None:
        self.v = 1.5

    def bump(self) -> int:
        self.v = 2.5
        return 1


def g(a: float, b: int) -> float:
    return a + b


p = P()
assert g(p.v, sum([p.bump() for i in range(1)])) == 2.5


def missing_key() -> int:
    d = defaultdict(int)
    return f(d["k"], len([t() for i in range(1)]))


assert missing_key() == 1

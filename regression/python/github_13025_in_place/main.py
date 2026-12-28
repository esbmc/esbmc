# Operands that a comprehension in a later one must leave where they are (#13025).
k = 0
c = 0


def reset() -> None:
    global k
    k = 0


def t() -> int:
    global c
    c += 1
    return c


def one() -> int:
    return 1


def same(s: str) -> str:
    return s


class Q:

    def __init__(self) -> None:
        self.v = 1


class P:

    def __init__(self) -> None:
        self.q = Q()

    def bump(self) -> int:
        self.q.v = 5
        return 1


def value(q: Q, b: int) -> int:
    return q.v


# The target of a walrus is not read.
assert (k := sum([one() for i in range(1)])) == 1
assert k == 1

# A chained comparison stops at the first pair that is false.
assert not 5 < k < t() < len([one() for i in range(1)])
assert c == 0

# The argument is the instance, not a copy.
p = P()
assert value(p.q, len([p.bump() for i in range(1)])) == 5

d = {"a": {"b": 3}}
assert d["a"]["b"] + len([one() for i in range(1)]) == 4
e = {"a": 1, "b": 2}
assert e.keys() == {same(x) for x in ["a", "b"]}

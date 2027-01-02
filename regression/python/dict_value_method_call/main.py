class P:

    def __init__(self, x: float):
        self.x = x

    def bump(self) -> None:
        self.x += 1.0

    def get(self) -> float:
        return self.x


class Q(P):
    pass


def bump_in(items: dict[str, P], key: str) -> None:
    items[key].bump()


def local() -> None:
    m = {"a": P(1.0)}
    m["a"].bump()
    assert m["a"].get() == 2.0


d = {"a": P(1.0), "b": P(5.0)}
d["a"].bump()
assert d["a"].x == 2.0
assert d["b"].get() == 5.0
k = "b"
d[k].bump()
assert d["b"].x == 6.0

e: dict[str, P] = {}
e["a"] = P(3.0)
bump_in(e, "a")
assert e["a"].x == 4.0

f = {"a": Q(7.0)}
f["a"].bump()
assert f["a"].x == 8.0

local()

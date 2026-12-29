class P:

    def __init__(self, x: float):
        self.x = x

    def bump(self) -> None:
        self.x += 1.0


def set5(p: P) -> None:
    p.x = 5.0


def get(d: dict[str, P], k: str) -> P:
    return d[k]


def in_function() -> None:
    d = {"a": P(1.0)}
    v = d["a"]
    v.x = 7.0
    assert d["a"].x == 7.0


p = P(1.0)
d = {"a": p}
v = d["a"]
assert v is p
assert bool(v)

v.x = 2.0
assert d["a"].x == 2.0
d["a"].x = 3.0
assert v.x == 3.0
v.bump()
assert d["a"].x == 4.0

set5(d["a"])
assert v.x == 5.0
w = get(d, "a")
w.x = 6.0
assert d["a"].x == 6.0

e = {}
e["b"] = P(1.0)
u = e["b"]
u.x = 8.0
assert e["b"].x == 8.0

in_function()

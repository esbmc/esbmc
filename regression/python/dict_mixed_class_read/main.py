class P:

    def __init__(self, x: float):
        self.x = x

    def bump(self) -> None:
        self.x += 1.0


class R:

    def __init__(self, y: float):
        self.y = y

    def bump(self) -> None:
        self.y += 10.0


d = {"a": P(1.0), "b": R(2.0)}
p = d["a"]
assert p.x == 1.0
v = d["b"]
assert isinstance(v, R)
assert v.y == 2.0
v.bump()
assert d["b"].y == 12.0

e = {"a": P(1.0)}
e["b"] = R(3.0)
k = "b"
w = e[k]
assert w.y == 3.0

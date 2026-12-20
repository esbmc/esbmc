class P:

    def __init__(self, x: float):
        self.x = x


d = {"a": 1 + 2j}
v = d.get("a")
assert v is not None
assert v.real == 1.0
assert v.imag == 2.0

e = {"p": P(3.0)}
w = e.get("p")
assert w is not None
assert w.x == 3.0

n = d.get("z")
try:
    r = n.real
    assert False
except AttributeError:
    pass


def f() -> None:
    g = {"b": 4 + 5j}
    u = g.get("b")
    assert u.imag == 5.0


f()

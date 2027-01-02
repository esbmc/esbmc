from typing import Optional


class C:

    def __init__(self, n: int):
        assert n >= 0
        self.n = n


class H:

    def __init__(self):
        self.c: Optional[C] = None


def get(o: Optional[C]) -> C:
    return o or C(2)


def local() -> int:
    o: Optional[C] = None
    w = o or C(2)
    return w.n


o: Optional[C] = None
p: Optional[C] = None
t = C(5)

# Each constructor-call operand is built into an object of its own.
w = o or C(2)
assert w.n == 2
v: C = o or C(4)
assert v.n == 4
w.n = 9
assert v.n == 4

a = t and C(3)
assert a.n == 3
# An operand Python does not evaluate is not built.
b = t or C(-1)
assert b.n == 5
g = (o and C(-1)) or C(1)
assert g.n == 1
c = o or p or C(6)
assert c.n == 6
d = o or (p or C(7))
assert d.n == 7

h = H()
h.c = o or C(8)
assert h.c.n == 8

for i in range(3):
    e = o or C(i)
    assert e.n == i

assert local() == 2
assert get(None).n == 2
assert get(t).n == 5

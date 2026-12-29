class Base:

    def __init__(self, **kwargs):
        self.a = kwargs.get("a", 1)


class Point:

    def __init__(self, x, **kwargs):
        self.x = x
        self.y = kwargs.get("y")
        self.z = kwargs.get("z", "s")


c = Base(a=5)
assert c.a == 5
d = Base()
assert d.a == 1
assert c.a + d.a == 6

p = Point(1, z="t")
assert p.y is None and p.z == "t"
q = Point(2, y=3)
assert q.y == 3 and q.z == "s"

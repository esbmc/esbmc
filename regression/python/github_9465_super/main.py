class Base:
    def __init__(self, **kwargs):
        self.a = kwargs.get("a", 1)
        self.shared = kwargs.get("s", 0)


class Child(Base):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.b = kwargs.get("b", 2)
        self.t = kwargs.get("s", 0) + 1


b = Base(a=7)
assert b.a == 7 and b.shared == 0
c = Child(a=3, s=4)
assert c.a == 3 and c.b == 2 and c.shared == 4 and c.t == 5
d = Child()
assert d.a == 1 and d.b == 2 and d.t == 1

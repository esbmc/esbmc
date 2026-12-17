# Issue #10346: **kwargs forwarded from two subclasses to one base
class Base:

    def __init__(self, **kwargs):
        self.a = kwargs.get("a", 1)


class Child(Base):

    def __init__(self, **kwargs):
        Base.__init__(self, **kwargs)
        self.b = kwargs.get("b", 2)


class Other(Base):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.b = kwargs.get("b", 2)


c = Child(b=5)
assert c.a == 1 and c.b == 5
d = Other(a=7)
assert d.a == 7
assert d.b == 5

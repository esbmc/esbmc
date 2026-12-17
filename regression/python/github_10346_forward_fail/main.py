# Issue #10346: **kwargs forwarded from a subclass constructor
class Base:

    def __init__(self, **kwargs):
        self.a = kwargs.get("a", 1)


class Child(Base):

    def __init__(self, **kwargs):
        Base.__init__(self, **kwargs)
        self.b = kwargs.get("b", 2)


c = Child(b=5)
assert c.a == 1
assert c.b == 2

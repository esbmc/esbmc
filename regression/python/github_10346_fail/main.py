class Base:

    def __init__(self, **kwargs):
        self.a = kwargs.get("a", 1)


c = Base(a=5)
d = Base()
assert d.a == 5

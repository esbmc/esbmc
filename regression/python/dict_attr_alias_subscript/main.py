class C:
    def __init__(self, **kwargs):
        self.opts = kwargs


c = C(a=1, b=2)
assert c.opts["b"] == 2

class Op:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def compute(self):
        return self.a + self.b


assert isinstance(Op(1, 2), Op) and not isinstance(Op("a", "b"), Op)

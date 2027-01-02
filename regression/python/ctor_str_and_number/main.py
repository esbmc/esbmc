class Op:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def compute(self):
        return self.a + self.b


assert Op(1, 2).compute() == 3
assert Op("a", "b").compute() == "ab"

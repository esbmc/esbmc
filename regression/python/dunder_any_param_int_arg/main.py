class A:
    def __init__(self, v: int):
        self.v = v

    def __add__(self, other):
        return self.v + 1


a = A(1)
b = a + 5
assert b == 2

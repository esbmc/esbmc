class A:

    def __init__(self, n: int) -> None:
        self.n = n
        self.op = 0

    def enable(self) -> None:
        self.op = self.double

    def double(self) -> int:
        return 2 * self.n


a = A(4)
assert a.op == 0
a.enable()
assert a.op != 0
r = a.op()
assert r == 9
b = A(3)
assert b.op == 0

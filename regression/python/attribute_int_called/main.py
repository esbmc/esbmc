class A:

    def __init__(self) -> None:
        self.op = 0

    def enable(self) -> None:
        self.op = self.one

    def one(self) -> int:
        return 1


a = A()
ok = False
try:
    a.op()
except TypeError:
    ok = True
assert ok

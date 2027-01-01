class A:
    smth = 1

    def __init__(self, k: int):
        if k == 0:
            self.smth = self.f
        elif k == 1:
            self.smth = 42

    def f(self) -> int:
        return 7


a = A(2)
assert a.smth == 1

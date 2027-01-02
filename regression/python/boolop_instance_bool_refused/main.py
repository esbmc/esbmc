class C:

    def __init__(self, n: int):
        self.n = n

    def __bool__(self) -> bool:
        return self.n != 0


x = C(0)
m = x and x.n
assert not m

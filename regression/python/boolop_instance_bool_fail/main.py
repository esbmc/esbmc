class C:

    def __init__(self, n: int):
        self.n = n

    def __bool__(self) -> bool:
        return self.n != 0


x = C(0)
y = C(1)
z = x or y
assert z.n == 0

class V:
    def __init__(self, a: int) -> None:
        self.a = a

    def __pow__(self, o: int) -> int:
        return self.a + o

    def __rpow__(self, o: int) -> int:
        return o * 10 + self.a


v = V(3)
assert v ** 4 == 7
assert 2 ** v == 23
w = V(5)
assert w ** v.a == 8

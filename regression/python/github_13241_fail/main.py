class V:
    def __init__(self, a: int) -> None:
        self.a = a

    def __pow__(self, o: int) -> int:
        return self.a + o


v = V(3)
assert v ** 4 == 7
assert v ** 4 == 81

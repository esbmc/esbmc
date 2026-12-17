class M:
    def __init__(self) -> None:
        self.w: list[list[float]] = [[1.0, 2.0]]
        self.c: list[int] = [0, 1]

    def get(self, i: int) -> float:
        return self.w[0][i]


m = M()
assert m.get(1) == 2.0
